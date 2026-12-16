#if UNITY_EDITOR || DEVELOPMENT_BUILD
using StarterAssets;
using UnityEngine;

namespace Echophobia.AntiCheat
{
    /// <summary>
    /// RESEARCH & THESIS EVALUATION HARNESS ONLY (Compiled out of release builds!).
    ///
    /// Mirrors Alayed (2015)'s controlled in-engine cheat toggles to record authentic
    /// live Unity cheat telemetry sessions for Phase 5 Zero-Shot validation via
    /// `scripts/07_validate_real_unity_cheats.py`.
    ///
    /// Hotkeys (Editor / Development Build only):
    ///   F5 -> Toggle Speedhack (1.5x Move & Sprint speed)
    ///   F6 -> Toggle Smooth Aimbot Lock onto nearest enemy
    ///   F7 -> Toggle Infinite Stamina (Resource Exploit)
    ///   F8 -> Toggle Auto-BunnyHop Macro (periodic jump)
    /// </summary>
    public class CheatTestHarness : MonoBehaviour
    {
        [Header("Active Test Cheats (Editor / Dev Build Only)")]
        public bool EnableSpeedhack = false;
        [Range(1.1f, 2.0f)] public float SpeedMultiplier = 1.45f;

        public bool EnableAimbot = false;
        [Range(5f, 35f)] public float AimbotSmoothSpeed = 18f;

        public bool EnableInfiniteStamina = false;
        public bool EnableBunnyHopMacro = false;

        private FirstPersonController _fp;
        private CharacterController _cc;
        private PlayerManager _pm;
        private float _baseMoveSpeed = 4.0f;
        private float _baseSprintSpeed = 6.0f;
        private bool _capturedBase = false;
        private float _bhopTimer = 0f;

        private void Update()
        {
            if (Input.GetKeyDown(KeyCode.F5)) ToggleCheat(ref EnableSpeedhack, "Speedhack");
            if (Input.GetKeyDown(KeyCode.F6)) ToggleCheat(ref EnableAimbot, "Aimbot");
            if (Input.GetKeyDown(KeyCode.F7)) ToggleCheat(ref EnableInfiniteStamina, "InfiniteStamina");
            if (Input.GetKeyDown(KeyCode.F8)) ToggleCheat(ref EnableBunnyHopMacro, "BunnyHopMacro");

            if (_pm == null)
            {
                _pm = PlayerManager.LocalPlayerInstance;
                if (_pm == null) return;
                _fp = _pm.GetComponent<FirstPersonController>();
                _cc = _pm.GetComponent<CharacterController>();
                if (_fp != null && !_capturedBase)
                {
                    _baseMoveSpeed = _fp.MoveSpeed;
                    _baseSprintSpeed = _fp.SprintSpeed;
                    _capturedBase = true;
                }
            }

            ApplySpeedhack();
            ApplyAimbot();
            ApplyInfiniteStamina();
            ApplyBunnyHopMacro();
        }

        private void ToggleCheat(ref bool flag, string name)
        {
            flag = !flag;
            Debug.Log($"<color=magenta>[CheatTestHarness]</color> {name}: {(flag ? "ON" : "OFF")}");
            if (TelemetryRecorder.Instance != null)
            {
                TelemetryRecorder.Instance.LogEvent("TestCheatToggle", $"{name}={(flag ? 1 : 0)}");
            }
        }

        private void ApplySpeedhack()
        {
            if (_fp == null || !_capturedBase) return;
            if (EnableSpeedhack)
            {
                _fp.MoveSpeed = _baseMoveSpeed * SpeedMultiplier;
                _fp.SprintSpeed = _baseSprintSpeed * SpeedMultiplier;
            }
            else if (_fp.MoveSpeed > _baseMoveSpeed + 0.05f)
            {
                _fp.MoveSpeed = _baseMoveSpeed;
                _fp.SprintSpeed = _baseSprintSpeed;
            }
        }

        private void ApplyAimbot()
        {
            if (!EnableAimbot || _pm == null || _pm.PlayerCamera == null) return;

            Transform nearestEnemy = null;
            float bestDist = 30f;
            var players = PlayerManager.AllPlayers;
            for (int i = 0; i < players.Count; i++)
            {
                var other = players[i];
                if (other == null || other == _pm) continue;
                if (other.characterType == _pm.characterType) continue;
                float d = Vector3.Distance(_pm.transform.position, other.transform.position);
                if (d < bestDist)
                {
                    bestDist = d;
                    nearestEnemy = other.transform;
                }
            }

            if (nearestEnemy != null)
            {
                Vector3 dir = (nearestEnemy.position + Vector3.up * 1.1f) - _pm.PlayerCamera.transform.position;
                Vector3 flatDir = new Vector3(dir.x, 0f, dir.z);
                if (flatDir.sqrMagnitude > 0.01f)
                {
                    Quaternion targetYaw = Quaternion.LookRotation(flatDir.normalized, Vector3.up);
                    _pm.transform.rotation = Quaternion.Slerp(_pm.transform.rotation, targetYaw, Time.deltaTime * AimbotSmoothSpeed);
                }
            }
        }

        private void ApplyInfiniteStamina()
        {
            if (!EnableInfiniteStamina || _fp == null) return;
            _fp.StaminaDrainRate = 0.0f;
        }

        private void ApplyBunnyHopMacro()
        {
            if (!EnableBunnyHopMacro || _cc == null) return;
            _bhopTimer += Time.deltaTime;
            if (_bhopTimer >= 0.60f && _cc.isGrounded)
            {
                _bhopTimer = 0f;
                _cc.Move(Vector3.up * 0.45f);
            }
        }
    }
}
#endif
