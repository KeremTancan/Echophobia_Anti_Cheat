using System;
using System.Collections.Generic;
using UnityEngine;

namespace Echophobia.AntiCheat
{
    /// <summary>
    /// Exact C# mirror of `src/feature_engineering.py` (79 frozen float32 features)
    /// over a 30-second (300 ticks @ 10 Hz) sliding ring buffer of TelemetryRecorder ticks.
    ///
    /// Feature layout strictly matches `models/feature_contract.json` for zero-mismatch
    /// Unity Sentis ONNX inference (`echophobia_hybrid_anticheat.onnx`).
    /// </summary>
    public class AntiCheatFeatureExtractor
    {
        public const int FeatureCount = 79;
        public const int WindowTicks = 300; // 30s @ 10Hz
        private const float ValidDtMin = 0.02f;
        private const float ValidDtMax = 0.50f;
        private const float NominalDt = 0.10f;
        private const float NoiseActiveThresh = 4.0f;
        private const float DistSentinel = 900.0f;

        private readonly TelemetryRecorder.TelemetryTick[] _ring = new TelemetryRecorder.TelemetryTick[WindowTicks];
        private int _writeHead = 0;
        private int _count = 0;

        public int BufferedTicks => _count;
        public bool IsWindowReady => _count >= WindowTicks;

        public void Clear()
        {
            _writeHead = 0;
            _count = 0;
            Array.Clear(_ring, 0, WindowTicks);
        }

        public void PushTick(TelemetryRecorder.TelemetryTick tick)
        {
            if (tick == null) return;
            _ring[_writeHead] = tick;
            _writeHead = (_writeHead + 1) % WindowTicks;
            if (_count < WindowTicks) _count++;
        }

        private TelemetryRecorder.TelemetryTick GetOrdered(int i)
        {
            int idx = (_count < WindowTicks) ? i : (_writeHead + i) % WindowTicks;
            return _ring[idx];
        }

        private static float ShortestAngleDiffDeg(float curr, float prev)
        {
            float d = (curr - prev + 180f) % 360f;
            if (d < 0f) d += 360f;
            return d - 180f;
        }

        private static float Percentile(List<float> vals, float pct)
        {
            int n = vals.Count;
            if (n == 0) return 0f;
            vals.Sort();
            float idx = (pct / 100f) * (n - 1);
            int lo = Mathf.FloorToInt(idx);
            int hi = Mathf.CeilToInt(idx);
            if (lo == hi) return vals[lo];
            return Mathf.Lerp(vals[lo], vals[hi], idx - lo);
        }

        private static void ComputeBoolRunStats(
            bool[] arr, float durMin,
            out float activeRatio, out float togglesPerMin,
            out float meanRun, out float cvRun, out float oneTickRatio)
        {
            int n = arr.Length;
            int activeSum = 0;
            int toggles = 0;
            List<float> runs = new List<float>(32);
            int curRun = 0;

            for (int i = 0; i < n; i++)
            {
                if (arr[i])
                {
                    activeSum++;
                    curRun++;
                }
                else if (curRun > 0)
                {
                    runs.Add(curRun);
                    curRun = 0;
                }
                if (i > 0 && arr[i] != arr[i - 1]) toggles++;
            }
            if (curRun > 0) runs.Add(curRun);

            activeRatio = n > 0 ? (float)activeSum / n : 0f;
            togglesPerMin = toggles / Mathf.Max(durMin, 1e-4f);

            if (runs.Count == 0)
            {
                meanRun = 0f; cvRun = 0f; oneTickRatio = 0f;
                return;
            }

            float sum = 0f;
            int ones = 0;
            for (int i = 0; i < runs.Count; i++)
            {
                sum += runs[i];
                if (runs[i] <= 1.01f) ones++;
            }
            meanRun = sum / runs.Count;
            oneTickRatio = (float)ones / runs.Count;

            if (runs.Count >= 2 && meanRun > 0f)
            {
                float sq = 0f;
                for (int i = 0; i < runs.Count; i++)
                {
                    float d = runs[i] - meanRun;
                    sq += d * d;
                }
                cvRun = Mathf.Sqrt(sq / runs.Count) / meanRun;
            }
            else
            {
                cvRun = 0f;
            }
        }

        /// <summary>
        /// Populate `outFeatures` (length 79) matching Python's `ALL_FEATURES` contract.
        /// Returns false if fewer than WindowTicks (300) ticks have been buffered.
        /// </summary>
        public bool TryExtractFeatures(float[] outFeatures)
        {
            if (!IsWindowReady || outFeatures == null || outFeatures.Length < FeatureCount)
                return false;

            int n = WindowTicks;
            float durMin = Mathf.Max(n / 600f, 1e-3f);

            // Per-tick buffers
            float[] vel = new float[n];
            float[] dtArr = new float[n];
            bool[] validDt = new bool[n];
            float[] dposXz = new float[n];
            float[] posSpd = new float[n];
            float[] velDisc = new float[n];
            float[] velY = new float[n];
            bool[] ground = new bool[n];
            float[] gDist = new float[n];

            float[] angSpd = new float[n];
            float[] yawRate = new float[n];
            float[] pitchRate = new float[n];
            float[] angAcc = new float[n];
            float[] angJrk = new float[n];

            bool[] sprint = new bool[n];
            bool[] jump = new bool[n];
            bool[] act = new bool[n];
            bool[] inter = new bool[n];
            bool[] abil = new bool[n];

            var posList = new List<float>(n);
            var discList = new List<float>(n);
            var velList = new List<float>(n);
            var gDistList = new List<float>(n);
            var angList = new List<float>(n);
            var yawList = new List<float>(n);
            var pitchList = new List<float>(n);
            var accList = new List<float>(n);

            var eaList = new List<float>(n);
            var bAngList = new List<float>(n);
            var spSrList = new List<float>(n);

            // Accumulators
            float velSum = 0f, vyAbsSum = 0f, vyMax = 0f;
            int velGt65 = 0, velGt80 = 0, velGt110 = 0;
            int dposJumpCnt = 0, airborneCnt = 0, hoverCnt = 0;
            float gDistSum = 0f;
            int angGt500 = 0, pitchZeroCnt = 0;
            float jrkSum = 0f;

            int healthyCnt = 0, pounceCnt = 0, stunCnt = 0, chEnemyCnt = 0;
            int sightCnt = 0, noiseCnt = 0, blindCnt = 0;
            int ea10Cnt = 0, ea20Cnt = 0;
            int bAim15Cnt = 0, bAim30Cnt = 0;
            float bCloseSum = 0f, bDangSum = 0f;
            int sEnemyCnt = 0, sAim15Cnt = 0;
            int fakeMaskCnt = 0, fakeAim15Cnt = 0;

            float stamSum = 0f, stamMin = 100f;
            int spMovCnt = 0, spZeroDrainCnt = 0;
            int cdActiveCnt = 0, cdFastCnt = 0;
            float rayMinSum = 0f, rayFrontSum = 0f;
            int highVelWallCnt = 0;

            TelemetryRecorder.TelemetryTick prev = null;
            float prevEnemyDist = 999f;
            float prevAbsEnemyAng = 90f;
            bool prevHasEnemy = false;

            for (int i = 0; i < n; i++)
            {
                var cur = GetOrdered(i);
                vel[i] = cur.vel;
                velList.Add(cur.vel);
                velSum += cur.vel;
                if (cur.vel > 6.5f) velGt65++;
                if (cur.vel > 8.0f) velGt80++;
                if (cur.vel > 11.0f) velGt110++;

                velY[i] = cur.velY;
                float avy = Mathf.Abs(cur.velY);
                vyAbsSum += avy;
                if (avy > vyMax) vyMax = avy;

                ground[i] = cur.ground;
                gDist[i] = cur.groundDist;
                gDistList.Add(cur.groundDist);
                gDistSum += cur.groundDist;
                if (!cur.ground)
                {
                    airborneCnt++;
                    if (cur.groundDist > 1.8f && avy < 0.35f) hoverCnt++;
                }

                sprint[i] = cur.sprint;
                jump[i] = cur.jump;
                act[i] = cur.act;
                inter[i] = cur.inter;
                abil[i] = cur.abil;

                bool isHunter = cur.role == 1;
                bool isHealthy = cur.hpState == 0;
                if (isHealthy) healthyCnt++;
                if (cur.isPouncing) pounceCnt++;
                if (cur.stun) stunCnt++;

                bool chEnemy = isHunter ? (cur.tgtType == 7 || cur.tgtType == 5) : (cur.tgtType == 6);
                if (chEnemy) chEnemyCnt++;

                float eDist = isHunter ? cur.preyDist : cur.threatDist;
                float eAng = isHunter ? cur.preyAng : cur.threatAng;
                bool hasEnemy = eDist < DistSentinel;
                float absEAng = Mathf.Abs(eAng);

                bool hasActiveNoise = cur.noiseAge < NoiseActiveThresh;
                if (cur.hasSight) sightCnt++;
                if (hasActiveNoise) noiseCnt++;

                // Derivatives from prev tick
                float dtRaw = (i == 0 || prev == null) ? NominalDt : (cur.t - prev.t);
                bool vdt = (i > 0) && (dtRaw >= ValidDtMin) && (dtRaw <= ValidDtMax);
                float dtSafe = vdt ? dtRaw : NominalDt;
                dtArr[i] = dtRaw;
                validDt[i] = vdt;

                float closeSpd = 0f;
                float dAbsAng = 0f;
                float dStam = 0f;
                float stamRate = 0f;
                float dAbilCd = 0f;

                if (i > 0 && prev != null)
                {
                    float dpx = cur.px - prev.px;
                    float dpz = cur.pz - prev.pz;
                    dposXz[i] = Mathf.Sqrt(dpx * dpx + dpz * dpz);
                    posSpd[i] = vdt ? dposXz[i] / dtSafe : 0f;
                    velDisc[i] = vdt ? Mathf.Abs(posSpd[i] - cur.vel) : 0f;

                    float dp = ShortestAngleDiffDeg(cur.rx, prev.rx);
                    float dy = ShortestAngleDiffDeg(cur.ry, prev.ry);
                    pitchRate[i] = vdt ? Mathf.Abs(dp) / dtSafe : 0f;
                    yawRate[i] = vdt ? Mathf.Abs(dy) / dtSafe : 0f;
                    angSpd[i] = vdt ? Mathf.Sqrt(dp * dp + dy * dy) / dtSafe : 0f;
                    angAcc[i] = vdt ? Mathf.Abs(angSpd[i] - angSpd[i - 1]) / dtSafe : 0f;
                    angJrk[i] = vdt ? Mathf.Abs(angAcc[i] - angAcc[i - 1]) / dtSafe : 0f;

                    if (vdt && hasEnemy && prevHasEnemy)
                    {
                        closeSpd = -(eDist - prevEnemyDist) / dtSafe;
                        dAbsAng = absEAng - prevAbsEnemyAng;
                    }
                    if (vdt)
                    {
                        dStam = cur.stam - prev.stam;
                        stamRate = dStam / dtSafe;
                        dAbilCd = cur.abilCd - prev.abilCd;
                    }
                }

                if (vdt)
                {
                    posList.Add(posSpd[i]);
                    discList.Add(velDisc[i]);
                    if (dposXz[i] > 1.5f) dposJumpCnt++;
                    angList.Add(angSpd[i]);
                    yawList.Add(yawRate[i]);
                    pitchList.Add(pitchRate[i]);
                    accList.Add(angAcc[i]);
                    jrkSum += angJrk[i];
                    if (angSpd[i] > 500f) angGt500++;
                    if (pitchRate[i] < 0.5f) pitchZeroCnt++;
                }

                if (hasEnemy && isHealthy)
                {
                    eaList.Add(absEAng);
                    if (absEAng <= 10f) ea10Cnt++;
                    if (absEAng <= 20f) ea20Cnt++;

                    if (cur.hasSight)
                    {
                        sEnemyCnt++;
                        if (absEAng <= 15f) sAim15Cnt++;
                    }
                    else if (!hasActiveNoise)
                    {
                        blindCnt++;
                        bAngList.Add(absEAng);
                        if (absEAng <= 15f) bAim15Cnt++;
                        if (absEAng <= 30f) bAim30Cnt++;
                        bCloseSum += closeSpd;
                        bDangSum += dAbsAng;
                    }
                    else if (cur.noiseIsFake)
                    {
                        fakeMaskCnt++;
                        if (absEAng <= 15f) fakeAim15Cnt++;
                    }
                }

                // Stamina & Cooldown
                stamSum += cur.stam;
                if (cur.stam < stamMin) stamMin = cur.stam;
                if (cur.sprint && cur.vel > 3.5f && isHealthy && vdt)
                {
                    spMovCnt++;
                    spSrList.Add(stamRate);
                    if (dStam >= -0.05f) spZeroDrainCnt++;
                }
                if (cur.abilCd > 0.2f && vdt && dAbilCd < 0f)
                {
                    cdActiveCnt++;
                    if (dAbilCd / dtSafe < -1.25f) cdFastCnt++;
                }

                // LIDAR
                float rMin = 10f;
                float rFront = 10f;
                if (cur.rays != null && cur.rays.Length >= 5)
                {
                    for (int r = 0; r < 5; r++)
                    {
                        if (cur.rays[r] < rMin) rMin = cur.rays[r];
                    }
                    rFront = cur.rays[2];
                }
                rayMinSum += rMin;
                rayFrontSum += rFront;
                if (cur.vel > 6.5f && rMin < 1.0f) highVelWallCnt++;

                prev = cur;
                prevEnemyDist = eDist;
                prevAbsEnemyAng = absEAng;
                prevHasEnemy = hasEnemy;
            }

            // Helper stats
            int nv = Mathf.Max(posList.Count, 1);
            float velMean = velSum / n;
            float velStd = StdDev(velList, velMean);
            float posMean = Mean(posList);
            float discMean = Mean(discList);
            float angMean = Mean(angList);
            float angStd = StdDev(angList, angMean);
            float yawMean = Mean(yawList);
            float yawStd = StdDev(yawList, yawMean);
            float pitchMean = Mean(pitchList);
            float accMean = Mean(accList);

            ComputeBoolRunStats(sprint, durMin, out float spR, out float spT, out float spM, out float spCv, out _);
            ComputeBoolRunStats(jump, durMin, out float jpR, out float jpT, out float jpM, out float jpCv, out float jp1);
            ComputeBoolRunStats(act, durMin, out float acR, out float acT, out float acM, out _, out float ac1);
            ComputeBoolRunStats(inter, durMin, out float inR, out _, out _, out _, out _);
            ComputeBoolRunStats(abil, durMin, out _, out float abT, out _, out _, out _);

            float eaMean = eaList.Count > 0 ? Mean(eaList) : 90f;
            float eaP10 = eaList.Count > 0 ? Percentile(new List<float>(eaList), 10f) : 90f;
            float eaStd = eaList.Count > 0 ? StdDev(eaList, eaMean) : 0f;
            float ea10 = eaList.Count > 0 ? (float)ea10Cnt / eaList.Count : 0f;
            float ea20 = eaList.Count > 0 ? (float)ea20Cnt / eaList.Count : 0f;

            float bAngMean = bAngList.Count > 0 ? Mean(bAngList) : 90f;
            float bAim15 = bAngList.Count > 0 ? (float)bAim15Cnt / bAngList.Count : 0f;
            float bAim30 = bAngList.Count > 0 ? (float)bAim30Cnt / bAngList.Count : 0f;
            float sAim15 = sEnemyCnt > 0 ? (float)sAim15Cnt / sEnemyCnt : 0f;
            float blindVsSight = bAim15 / (sAim15 + 0.05f);
            float bCloseMean = blindCnt > 0 ? bCloseSum / blindCnt : 0f;
            float bDangMean = blindCnt > 0 ? bDangSum / blindCnt : 0f;
            float fakeAim15 = fakeMaskCnt > 0 ? (float)fakeAim15Cnt / fakeMaskCnt : 0f;

            float spSrMean = spSrList.Count > 0 ? Mean(spSrList) : -15f;
            float spSrP90 = spSrList.Count > 0 ? Percentile(spSrList, 90f) : -15f;
            float spZeroDrain = spMovCnt > 0 ? (float)spZeroDrainCnt / spMovCnt : 0f;
            float cdFast = cdActiveCnt > 0 ? (float)cdFastCnt / cdActiveCnt : 0f;

            // Pack exact 79 features in frozen contract order
            int k = 0;
            // Locomotion (14)
            outFeatures[k++] = velMean;
            outFeatures[k++] = velStd;
            outFeatures[k++] = Percentile(velList, 95f);
            outFeatures[k++] = velList[velList.Count - 1];
            outFeatures[k++] = (float)velGt65 / n;
            outFeatures[k++] = (float)velGt80 / n;
            outFeatures[k++] = (float)velGt110 / n;
            outFeatures[k++] = posMean;
            outFeatures[k++] = Percentile(posList, 95f);
            outFeatures[k++] = posList.Count > 0 ? posList[posList.Count - 1] : 0f;
            outFeatures[k++] = discMean;
            outFeatures[k++] = Percentile(discList, 95f);
            outFeatures[k++] = discList.Count > 0 ? discList[discList.Count - 1] : 0f;
            outFeatures[k++] = (float)dposJumpCnt / nv;

            // Vertical / Airborne (6)
            outFeatures[k++] = vyAbsSum / n;
            outFeatures[k++] = vyMax;
            outFeatures[k++] = (float)airborneCnt / n;
            outFeatures[k++] = gDistSum / n;
            outFeatures[k++] = Percentile(gDistList, 95f);
            outFeatures[k++] = (float)hoverCnt / n;

            // Camera / Aim (14)
            outFeatures[k++] = angMean;
            outFeatures[k++] = angStd;
            outFeatures[k++] = Percentile(angList, 95f);
            outFeatures[k++] = angList.Count > 0 ? angList[angList.Count - 1] : 0f;
            outFeatures[k++] = (float)angGt500 / nv;
            outFeatures[k++] = yawMean;
            outFeatures[k++] = Percentile(yawList, 95f);
            outFeatures[k++] = yawStd;
            outFeatures[k++] = pitchMean;
            outFeatures[k++] = Percentile(pitchList, 95f);
            outFeatures[k++] = (float)pitchZeroCnt / nv;
            outFeatures[k++] = accMean;
            outFeatures[k++] = Percentile(accList, 95f);
            outFeatures[k++] = jrkSum / nv;

            // Input timing / #Field (15)
            outFeatures[k++] = spR; outFeatures[k++] = spT; outFeatures[k++] = spM; outFeatures[k++] = spCv;
            outFeatures[k++] = jpR; outFeatures[k++] = jpT; outFeatures[k++] = jpM; outFeatures[k++] = jpCv; outFeatures[k++] = jp1;
            outFeatures[k++] = acR; outFeatures[k++] = acT; outFeatures[k++] = acM; outFeatures[k++] = ac1;
            outFeatures[k++] = inR; outFeatures[k++] = abT;

            // GameState (30)
            outFeatures[k++] = GetOrdered(0).role == 1 ? 1f : 0f;
            outFeatures[k++] = (float)healthyCnt / n;
            outFeatures[k++] = (float)pounceCnt / n;
            outFeatures[k++] = (float)stunCnt / n;

            outFeatures[k++] = (float)chEnemyCnt / n;
            outFeatures[k++] = eaMean;
            outFeatures[k++] = eaP10;
            outFeatures[k++] = ea10;
            outFeatures[k++] = ea20;
            outFeatures[k++] = eaStd;

            outFeatures[k++] = (float)sightCnt / n;
            outFeatures[k++] = (float)noiseCnt / n;
            outFeatures[k++] = (float)blindCnt / n;
            outFeatures[k++] = bAngMean;
            outFeatures[k++] = bAim15;
            outFeatures[k++] = bAim30;
            outFeatures[k++] = blindVsSight;
            outFeatures[k++] = bCloseMean;
            outFeatures[k++] = bDangMean;
            outFeatures[k++] = fakeAim15;

            outFeatures[k++] = stamSum / n;
            outFeatures[k++] = stamMin;
            outFeatures[k++] = (float)spMovCnt / n;
            outFeatures[k++] = spSrMean;
            outFeatures[k++] = spSrP90;
            outFeatures[k++] = spZeroDrain;
            outFeatures[k++] = cdFast;

            outFeatures[k++] = rayMinSum / n;
            outFeatures[k++] = rayFrontSum / n;
            outFeatures[k++] = (float)highVelWallCnt / n;

            // Sanitize NaN/Inf
            for (int i = 0; i < FeatureCount; i++)
            {
                if (float.IsNaN(outFeatures[i]) || float.IsInfinity(outFeatures[i]))
                    outFeatures[i] = 0f;
            }
            return true;
        }

        private static float Mean(List<float> vals)
        {
            if (vals.Count == 0) return 0f;
            float s = 0f;
            for (int i = 0; i < vals.Count; i++) s += vals[i];
            return s / vals.Count;
        }

        private static float StdDev(List<float> vals, float mean)
        {
            if (vals.Count == 0) return 0f;
            float sq = 0f;
            for (int i = 0; i < vals.Count; i++)
            {
                float d = vals[i] - mean;
                sq += d * d;
            }
            return Mathf.Sqrt(sq / vals.Count);
        }
    }
}
