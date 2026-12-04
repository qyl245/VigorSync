(function attachStartupSequence(globalScope) {
  "use strict";

  const DEFAULT_OPTIONS = {
    cameraReadyMs: 900,
    countdownSeconds: 3,
    countdownStepMs: 1000,
    revealHoldMs: 600,
  };

  function resolveStartupDiagnostics({
    phase,
    confidence = 0,
    jointAngle = null,
    minConfidence = 0.5,
  }) {
    if (["countdown", "complete"].includes(phase)) {
      return {
        personLabel: "已检测",
        personState: "ok",
        confidenceLabel: confidence
          ? `${Math.round(Number(confidence) * 100)}%`
          : "--",
        jointLabel: "已入镜",
        jointState: "ok",
        guidance: "姿态已锁定，请保持站位",
      };
    }

    const value = Math.max(0, Number(confidence) || 0);
    const hasBody = value > 0 || jointAngle !== null;
    const hasJoint = jointAngle !== null && Number.isFinite(Number(jointAngle));
    let guidance = "保持站位，正在确认姿态";
    if (phase === "camera") {
      guidance = "正在连接镜端摄像头";
    } else if (!hasBody) {
      guidance = "未检测到人体，请站到画面中央并保持全身入镜";
    } else if (!hasJoint) {
      guidance = "关键关节未入镜，请后退或调整镜面机位";
    } else if (value < minConfidence) {
      guidance = "检测到人体，但画面不够清晰，请补充光线并保持稳定";
    }

    return {
      personLabel: hasBody ? "已检测" : "未检测",
      personState: hasBody ? "ok" : "missing",
      confidenceLabel: value ? `${Math.round(value * 100)}%` : "--",
      jointLabel: hasJoint ? "已入镜" : "未入镜",
      jointState: hasJoint ? "ok" : "missing",
      guidance,
    };
  }

  function resolveStartupView({
    elapsedMs,
    readyElapsedMs = null,
    cameraReadyMs = DEFAULT_OPTIONS.cameraReadyMs,
    countdownSeconds = DEFAULT_OPTIONS.countdownSeconds,
    countdownStepMs = DEFAULT_OPTIONS.countdownStepMs,
    revealHoldMs = DEFAULT_OPTIONS.revealHoldMs,
  }) {
    const elapsed = Math.max(0, Number(elapsedMs) || 0);
    const ready =
      readyElapsedMs !== null &&
      Number.isFinite(Number(readyElapsedMs)) &&
      Number(readyElapsedMs) >= 0;
    const readyElapsed = ready ? Number(readyElapsedMs) : null;
    const cameraReady = ready || elapsed >= cameraReadyMs;

    if (!ready) {
      return {
        phase: cameraReady ? "recognizing" : "camera",
        cameraState: cameraReady ? "done" : "active",
        poseState: cameraReady ? "active" : "pending",
        postureState: "pending",
        countdownValue: null,
        complete: false,
        dismiss: false,
        message: cameraReady
          ? "请站到镜前，保持全身入镜"
          : "正在连接镜端摄像头",
      };
    }

    const countdownElapsed = Math.max(0, elapsed - readyElapsed);
    const countdownDuration = countdownSeconds * countdownStepMs;
    const dismissAt = countdownDuration + revealHoldMs;
    const remaining = Math.max(
      0,
      Math.ceil((countdownDuration - countdownElapsed) / countdownStepMs),
    );
    const complete = countdownElapsed >= countdownDuration;

    return {
      phase: complete ? "complete" : "countdown",
      cameraState: "done",
      poseState: "done",
      postureState: "done",
      countdownValue: complete ? null : remaining,
      complete,
      dismiss: countdownElapsed >= dismissAt,
      message: complete ? "开始训练" : "倒计时结束后开始计数",
    };
  }

  const api = { resolveStartupDiagnostics, resolveStartupView };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  globalScope.VigorStartupSequence = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
