using System;
using Photon.Pun;
using UnityEngine;

namespace Echophobia.AntiCheat
{
    /// <summary>
    /// Layer 1 (Static / Server-Clock Protection):
    /// Detects client-side Speedhack (Cheat Engine Speedhack / Time.timeScale manipulation)
    /// and impossible authoritative displacement by comparing local Unity elapsed time
    /// against Photon's authoritative ServerTimestamp (milliseconds).
    ///
    /// Designed to layer cleanly on top of Anti-Cheat Toolkit (ACTk) memory obfuscation.
    /// </summary>
    public class ServerTimestampValidator : MonoBehaviourPun
    {
        [Header("Clock Drift & Speedhack Thresholds")]
        [Tooltip("Sample interval in real seconds between clock checks.")]
        [SerializeField] private float _checkIntervalSec = 2.0f;

        [Tooltip("Allowed drift tolerance (e.g., 0.18 = 18% drift allowed for jitter/FPS hiccups).")]
        [SerializeField] private float _maxAllowedDriftRatio = 0.18f;

        [Tooltip("Consecutive drift windows required before raising a static violation (prevents 1-spike FP).")]
        [SerializeField] private int _consecutiveViolationsToFlag = 3;

        [Header("Authoritative Displacement Ceilings (Verified in Phase 1 EDA)")]
        [Tooltip("Runner/Hunter sprint max is 6.0 m/s; Pounce max is 10.0 m/s. Buffer prevents lag FPs.")]
        [SerializeField] private float _maxLegitNormalSpeed = 8.2f;
        [SerializeField] private float _maxLegitPounceSpeed = 12.5f;

        public float LastClockDriftRatio { get; private set; } = 1.0f;
        public float LastAuthoritativeSpeed { get; private set; } = 0.0f;
        public int StaticViolationCount { get; private set; } = 0;

        /// <summary>Fired when persistent static/clock tampering is confirmed: (violationType, severityScore 0..1).</summary>
        public static event Action<string, float> OnStaticViolationDetected;

        private bool _initialized = false;
        private int _lastServerTsMs;
        private float _lastUnityTime;
        private float _lastRealtime;
        private Vector3 _lastPosition;
        private float _timer;
        private int _consecutiveDriftStrikes;
        private int _consecutiveSpeedStrikes;

        private Transform _trackedTransform;
        private HunterAttack _hunterAttack;

        private void Update()
        {
            if (!PhotonNetwork.InRoom) return;

            if (_trackedTransform == null)
            {
                var localPm = PlayerManager.LocalPlayerInstance;
                if (localPm == null) return;
                _trackedTransform = localPm.transform;
                _hunterAttack = localPm.GetComponent<HunterAttack>();
                ResetBaseline();
                return;
            }

            // Immediate Time.timeScale tampering check (must be ~1.0 in online play)
            if (Mathf.Abs(Time.timeScale - 1.0f) > 0.05f && Time.timeScale > 0.01f)
            {
                StaticViolationCount++;
                OnStaticViolationDetected?.Invoke($"TimeScaleTamper({Time.timeScale:F2})", 1.0f);
            }

            _timer += Time.unscaledDeltaTime;
            if (_timer < _checkIntervalSec) return;
            _timer = 0f;

            EvaluateServerClockAndSpeed();
        }

        private void ResetBaseline()
        {
            _lastServerTsMs = PhotonNetwork.ServerTimestamp;
            _lastUnityTime = Time.time;
            _lastRealtime = Time.realtimeSinceStartup;
            _lastPosition = _trackedTransform != null ? _trackedTransform.position : Vector3.zero;
            _initialized = true;
        }

        private void EvaluateServerClockAndSpeed()
        {
            if (!_initialized)
            {
                ResetBaseline();
                return;
            }

            int nowServerMs = PhotonNetwork.ServerTimestamp;
            // Signed unchecked diff handles Photon's 32-bit millisecond wrap-around safely
            int deltaServerMs = unchecked(nowServerMs - _lastServerTsMs);
            float deltaServerSec = deltaServerMs / 1000.0f;

            float nowUnity = Time.time;
            float nowReal = Time.realtimeSinceStartup;
            float deltaUnitySec = nowUnity - _lastUnityTime;
            float deltaRealSec = nowReal - _lastRealtime;

            Vector3 nowPos = _trackedTransform.position;
            Vector3 flatDelta = new Vector3(nowPos.x - _lastPosition.x, 0f, nowPos.z - _lastPosition.z);

            // Update baselines before threshold checks
            _lastServerTsMs = nowServerMs;
            _lastUnityTime = nowUnity;
            _lastRealtime = nowReal;
            _lastPosition = nowPos;

            // Skip invalid/pause/reconnect intervals
            if (deltaServerSec < 0.5f || deltaServerSec > 10.0f)
            {
                _consecutiveDriftStrikes = 0;
                _consecutiveSpeedStrikes = 0;
                return;
            }

            // 1. Photon Server Clock vs Local Game Clock Ratio (Cheat Engine Speedhack detector)
            float unityDriftRatio = deltaUnitySec / deltaServerSec;
            float realDriftRatio = deltaRealSec / deltaServerSec;
            LastClockDriftRatio = Mathf.Max(unityDriftRatio, realDriftRatio);

            if (LastClockDriftRatio > 1.0f + _maxAllowedDriftRatio || LastClockDriftRatio < 1.0f - _maxAllowedDriftRatio)
            {
                _consecutiveDriftStrikes++;
                if (_consecutiveDriftStrikes >= _consecutiveViolationsToFlag)
                {
                    StaticViolationCount++;
                    float sev = Mathf.Clamp01((Mathf.Abs(LastClockDriftRatio - 1.0f) - _maxAllowedDriftRatio) / 0.5f + 0.6f);
                    Debug.LogWarning($"<color=red>[AntiCheat:Static]</color> Server-Clock Speedhack Drift Detected! Ratio={LastClockDriftRatio:F2}x");
                    OnStaticViolationDetected?.Invoke($"ServerClockDrift({LastClockDriftRatio:F2}x)", sev);
                }
            }
            else
            {
                _consecutiveDriftStrikes = Mathf.Max(0, _consecutiveDriftStrikes - 1);
            }

            // 2. Authoritative Horizontal Displacement vs Photon Server Time
            LastAuthoritativeSpeed = flatDelta.magnitude / deltaServerSec;
            bool isPouncing = _hunterAttack != null && _hunterAttack.IsPouncing;
            float speedCeiling = isPouncing ? _maxLegitPounceSpeed : _maxLegitNormalSpeed;

            if (LastAuthoritativeSpeed > speedCeiling)
            {
                _consecutiveSpeedStrikes++;
                if (_consecutiveSpeedStrikes >= _consecutiveViolationsToFlag)
                {
                    StaticViolationCount++;
                    float sev = Mathf.Clamp01((LastAuthoritativeSpeed - speedCeiling) / 6.0f + 0.6f);
                    Debug.LogWarning($"<color=red>[AntiCheat:Static]</color> Authoritative Speed Violation! {LastAuthoritativeSpeed:F2} m/s > {speedCeiling:F1} m/s");
                    OnStaticViolationDetected?.Invoke($"AuthoritativeSpeed({LastAuthoritativeSpeed:F1}m/s)", sev);
                }
            }
            else
            {
                _consecutiveSpeedStrikes = Mathf.Max(0, _consecutiveSpeedStrikes - 1);
            }
        }
    }
}
