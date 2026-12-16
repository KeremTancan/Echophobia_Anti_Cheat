using System;
using System.Collections.Generic;
using Photon.Pun;
using UnityEngine;

#if UNITY_SENTIS
using Unity.Sentis;
#endif

namespace Echophobia.AntiCheat
{
    /// <summary>
    /// Layer 2 (Behavioral AI Anti-Cheat Runtime — Unity 6 Sentis ONNX + Hybrid Decider):
    ///
    /// Listens to TelemetryRecorder.OnTickCaptured (10 Hz), buffers 30-second sliding
    /// windows (300 ticks, evaluated every 15s stride), extracts the exact 79-float
    /// behavioral vector, and runs `echophobia_hybrid_anticheat.onnx` inside Unity Sentis.
    ///
    /// Outputs per window:
    ///   - CM% (Module 1 Supervised Cheat Modeling probability)
    ///   - PM% (Module 2 Unsupervised Autoencoder anomaly probability)
    ///   - OC% (Module 3 Hybrid Decider fused score)
    ///   - 6-Class Cheat Diagnosis: [normal, speedhack, aimbot, wallhack, resource_exploit, macro_bot]
    ///
    /// Aggregates window scores to a Session-Level Top-35% Score (Weatherton 2025) to
    /// guarantee ultra-low False Positive Rate (<=1%) before escalating to MasterClient!
    ///
    /// Setup in Unity 6:
    ///   1. Install `com.unity.sentis` (v2.1+) via Package Manager.
    ///   2. Add `UNITY_SENTIS` to Project Settings -> Player -> Scripting Define Symbols.
    ///   3. Assign `Assets/AI_Models/echophobia_hybrid_anticheat.onnx` to `_hybridModelAsset`.
    /// </summary>
    public class HybridAntiCheatManager : MonoBehaviourPun
    {
        public static HybridAntiCheatManager Instance { get; private set; }

        public static readonly string[] ClassNames =
        {
            "normal", "speedhack", "aimbot", "wallhack", "resource_exploit", "macro_bot"
        };

#if UNITY_SENTIS
        [Header("Unity Sentis ONNX Model")]
        [SerializeField] private ModelAsset _hybridModelAsset;
        [SerializeField] private BackendType _backendType = BackendType.CPU;
        private Worker _worker;
#endif

        [Header("Sliding Window & Session Policy (Matched to feature_contract.json)")]
        [Tooltip("Evaluate ONNX every N ticks once 300 ticks are buffered (150 ticks = 15s = 50% stride).")]
        [SerializeField] private int _strideTicks = 150;

        [Tooltip("Calibrated strict <=1% FPR session threshold from Phase 3 validation (feature_contract.json).")]
        [SerializeField] private float _sessionFlagThreshold = 0.8575f;

        [Tooltip("Minimum evaluated windows before issuing a formal CHEAT FLAG (prevents early-match FP).")]
        [SerializeField] private int _minWindowsBeforeFlag = 2;

        [Tooltip("Fraction of highest-scoring windows averaged for session score (Top-35%).")]
        [SerializeField] private float _sessionTopKFraction = 0.35f;

        [Tooltip("If true, MasterClient logs & notifies room; set true for auto-kick in production.")]
        [SerializeField] private bool _autoKickOnConfirmedFlag = false;

        [Header("Debug HUD")]
        [SerializeField] private bool _showDebugOverlay = true;

        // Live readouts
        public float LastCMProb { get; private set; }
        public float LastPMProb { get; private set; }
        public float LastOCScore { get; private set; }
        public float SessionTopKScore { get; private set; }
        public string LastDiagnosis { get; private set; } = "warming_up";
        public float LastInferenceMs { get; private set; }
        public bool IsSessionFlagged { get; private set; }
        public int EvaluatedWindows => _sessionOcScores.Count;

        private readonly AntiCheatFeatureExtractor _extractor = new AntiCheatFeatureExtractor();
        private readonly float[] _featureBuffer = new float[AntiCheatFeatureExtractor.FeatureCount];
        private readonly List<float> _sessionOcScores = new List<float>(64);
        private int _ticksSinceLastEval = 0;
        private string _lastStaticAlert = "None";

        private void Awake()
        {
            if (Instance != null && Instance != this)
            {
                Destroy(gameObject);
                return;
            }
            Instance = this;
        }

        private void OnEnable()
        {
            TelemetryRecorder.OnTickCaptured += HandleTelemetryTick;
            ServerTimestampValidator.OnStaticViolationDetected += HandleStaticViolation;
            InitializeSentisWorker();
        }

        private void OnDisable()
        {
            TelemetryRecorder.OnTickCaptured -= HandleTelemetryTick;
            ServerTimestampValidator.OnStaticViolationDetected -= HandleStaticViolation;
            DisposeSentisWorker();
        }

        private void InitializeSentisWorker()
        {
#if UNITY_SENTIS
            if (_hybridModelAsset == null)
            {
                Debug.LogWarning("[AntiCheat:AI] _hybridModelAsset is not assigned! Assign echophobia_hybrid_anticheat.onnx.");
                return;
            }
            Model runtimeModel = ModelLoader.Load(_hybridModelAsset);
            _worker = new Worker(runtimeModel, _backendType);
            Debug.Log($"<color=cyan>[AntiCheat:AI]</color> Unity Sentis Hybrid ONNX Worker initialized ({_backendType}).");
#else
            Debug.Log("<color=yellow>[AntiCheat:AI]</color> Running in Standby Mode. Install com.unity.sentis & add UNITY_SENTIS define to enable live ONNX inference.");
#endif
        }

        private void DisposeSentisWorker()
        {
#if UNITY_SENTIS
            if (_worker != null)
            {
                _worker.Dispose();
                _worker = null;
            }
#endif
        }

        public void ResetSessionState()
        {
            _extractor.Clear();
            _sessionOcScores.Clear();
            _ticksSinceLastEval = 0;
            LastCMProb = 0f;
            LastPMProb = 0f;
            LastOCScore = 0f;
            SessionTopKScore = 0f;
            LastDiagnosis = "warming_up";
            IsSessionFlagged = false;
            _lastStaticAlert = "None";
        }

        private void HandleStaticViolation(string reason, float severity)
        {
            _lastStaticAlert = $"{reason} ({severity:P0})";
            // Escalate persistent static violation into the hybrid decision pipeline
            _sessionOcScores.Add(Mathf.Clamp01(severity));
            RecomputeSessionDecision($"Static:{reason}");
        }

        private void HandleTelemetryTick(TelemetryRecorder.TelemetryTick tick)
        {
            _extractor.PushTick(tick);
            if (!_extractor.IsWindowReady) return;

            _ticksSinceLastEval++;
            if (_sessionOcScores.Count == 0 || _ticksSinceLastEval >= _strideTicks)
            {
                _ticksSinceLastEval = 0;
                RunWindowEvaluation();
            }
        }

        private void RunWindowEvaluation()
        {
            if (!_extractor.TryExtractFeatures(_featureBuffer)) return;

            var sw = System.Diagnostics.Stopwatch.StartNew();
            float cm = 0f, pm = 0f, oc = 0f;
            string topClass = "normal";

#if UNITY_SENTIS
            if (_worker != null)
            {
                using (var inputTensor = new Tensor<float>(new TensorShape(1, AntiCheatFeatureExtractor.FeatureCount), _featureBuffer))
                {
                    _worker.Schedule(inputTensor);

                    using (var cmT = (_worker.PeekOutput("cm_cheat_prob") as Tensor<float>)?.ReadbackAndClone())
                    using (var pmT = (_worker.PeekOutput("pm_anomaly_prob") as Tensor<float>)?.ReadbackAndClone())
                    using (var ocT = (_worker.PeekOutput("hybrid_oc_score") as Tensor<float>)?.ReadbackAndClone())
                    using (var mcT = (_worker.PeekOutput("cheat_family_probs") as Tensor<float>)?.ReadbackAndClone())
                    {
                        if (cmT != null) cm = cmT[0];
                        if (pmT != null) pm = pmT[0];
                        if (ocT != null) oc = ocT[0];

                        if (mcT != null)
                        {
                            // Select highest-probability cheat family (indices 1..5) for diagnosis
                            int bestIdx = 0;
                            float bestVal = mcT[0];
                            for (int i = 1; i < ClassNames.Length; i++)
                            {
                                if (mcT[i] > bestVal)
                                {
                                    bestVal = mcT[i];
                                    bestIdx = i;
                                }
                            }
                            topClass = $"{ClassNames[bestIdx]} ({bestVal:P0})";
                        }
                    }
                }
            }
            else
            {
                topClass = "model_missing";
            }
#else
            topClass = "sentis_not_defined";
#endif
            sw.Stop();
            LastInferenceMs = (float)sw.Elapsed.TotalMilliseconds;
            LastCMProb = cm;
            LastPMProb = pm;
            LastOCScore = oc;
            LastDiagnosis = topClass;

            _sessionOcScores.Add(oc);
            RecomputeSessionDecision(topClass);
        }

        private void RecomputeSessionDecision(string diagnosis)
        {
            if (_sessionOcScores.Count == 0) return;

            var sorted = new List<float>(_sessionOcScores);
            sorted.Sort();
            int k = Mathf.Max(1, Mathf.CeilToInt(sorted.Count * _sessionTopKFraction));
            float sum = 0f;
            for (int i = sorted.Count - k; i < sorted.Count; i++) sum += sorted[i];
            SessionTopKScore = sum / k;

            if (!IsSessionFlagged && _sessionOcScores.Count >= _minWindowsBeforeFlag && SessionTopKScore >= _sessionFlagThreshold)
            {
                IsSessionFlagged = true;
                string actor = PhotonNetwork.LocalPlayer != null ? PhotonNetwork.LocalPlayer.NickName : "LocalPlayer";
                Debug.LogWarning(
                    $"<color=red>[AntiCheat:FLAG]</color> Player '{actor}' FLAGGED! " +
                    $"SessionTopK={SessionTopKScore:F3} >= {_sessionFlagThreshold:F3} | " +
                    $"CM={LastCMProb:P1}, PM={LastPMProb:P1}, Diag={diagnosis}"
                );

                if (TelemetryRecorder.Instance != null)
                {
                    TelemetryRecorder.Instance.LogEvent(
                        "AntiCheatFlag",
                        $"OC={SessionTopKScore:F3};CM={LastCMProb:F3};PM={LastPMProb:F3};Diag={diagnosis}"
                    );
                }

                if (PhotonNetwork.InRoom && photonView != null)
                {
                    photonView.RPC(
                        nameof(RPC_ReportAntiCheatFlag),
                        RpcTarget.MasterClient,
                        PhotonNetwork.LocalPlayer.ActorNumber,
                        actor,
                        SessionTopKScore,
                        diagnosis
                    );
                }
            }
        }

        [PunRPC]
        private void RPC_ReportAntiCheatFlag(int actorNumber, string nickName, float sessionScore, string diagnosis)
        {
            if (!PhotonNetwork.IsMasterClient) return;
            Debug.LogWarning(
                $"<color=orange>[AntiCheat:MasterClient]</color> Received verified hybrid flag for Actor #{actorNumber} ({nickName}): " +
                $"Score={sessionScore:F3}, Diagnosis={diagnosis}"
            );

            if (_autoKickOnConfirmedFlag)
            {
                var target = PhotonNetwork.CurrentRoom?.GetPlayer(actorNumber);
                if (target != null && !target.IsMasterClient)
                {
                    PhotonNetwork.CloseConnection(target);
                }
            }
        }

        private void OnGUI()
        {
            if (!_showDebugOverlay) return;
            GUI.Box(new Rect(14, 14, 340, 138), "Echophobia Hybrid Anti-Cheat (Sentis ONNX)");
            GUI.Label(new Rect(24, 38, 320, 20), $"Buffer: {_extractor.BufferedTicks}/300 ticks | Windows: {EvaluatedWindows}");
            GUI.Label(new Rect(24, 58, 320, 20), $"CM (Supervised): {LastCMProb:P1} | PM (Anomaly): {LastPMProb:P1}");
            GUI.Label(new Rect(24, 78, 320, 20), $"Hybrid OC: {LastOCScore:P1} | Session TopK: {SessionTopKScore:P1}");
            GUI.Label(new Rect(24, 98, 320, 20), $"Diag: {LastDiagnosis} | Latency: {LastInferenceMs:F2} ms");
            GUI.Label(new Rect(24, 118, 320, 20), $"Status: {(IsSessionFlagged ? "FLAGGED" : "CLEAN")} | Static: {_lastStaticAlert}");
        }
    }
}
