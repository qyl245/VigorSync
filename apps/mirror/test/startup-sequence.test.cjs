const test = require("node:test");
const assert = require("node:assert/strict");

const {
  resolveStartupDiagnostics,
  resolveStartupView,
} = require("../web/startup-sequence.js");

test("shows camera check before the camera path is ready", () => {
  const view = resolveStartupView({ elapsedMs: 250, readyElapsedMs: null });

  assert.equal(view.phase, "camera");
  assert.equal(view.cameraState, "active");
  assert.equal(view.poseState, "pending");
  assert.equal(view.countdownValue, null);
});

test("shows pose recognition after the camera settles", () => {
  const view = resolveStartupView({ elapsedMs: 1200, readyElapsedMs: null });

  assert.equal(view.phase, "recognizing");
  assert.equal(view.cameraState, "done");
  assert.equal(view.poseState, "active");
  assert.equal(view.postureState, "pending");
});

test("starts a three second countdown only after the session is ready", () => {
  assert.equal(
    resolveStartupView({ elapsedMs: 4000, readyElapsedMs: null }).countdownValue,
    null,
  );

  const countdown = resolveStartupView({
    elapsedMs: 4100,
    readyElapsedMs: 4000,
  });
  assert.equal(countdown.phase, "countdown");
  assert.deepEqual(
    [
      countdown.cameraState,
      countdown.poseState,
      countdown.postureState,
    ],
    ["done", "done", "done"],
  );
  assert.equal(countdown.countdownValue, 3);
});

test("counts down 3, 2, 1 and briefly shows start training", () => {
  const ready = 1000;

  assert.equal(
    resolveStartupView({ elapsedMs: 1900, readyElapsedMs: ready }).countdownValue,
    3,
  );
  assert.equal(
    resolveStartupView({ elapsedMs: 2100, readyElapsedMs: ready }).countdownValue,
    2,
  );
  assert.equal(
    resolveStartupView({ elapsedMs: 3300, readyElapsedMs: ready }).countdownValue,
    1,
  );

  const complete = resolveStartupView({
    elapsedMs: 4100,
    readyElapsedMs: ready,
  });
  assert.equal(complete.phase, "complete");
  assert.equal(complete.countdownValue, null);
  assert.equal(complete.complete, true);
  assert.equal(complete.dismiss, false);

  const dismissed = resolveStartupView({
    elapsedMs: 4700,
    readyElapsedMs: ready,
  });
  assert.equal(dismissed.dismiss, true);
});

test("a ready session marks camera and pose checks complete immediately", () => {
  const view = resolveStartupView({
    elapsedMs: 180,
    readyElapsedMs: 120,
  });

  assert.equal(view.cameraState, "done");
  assert.equal(view.poseState, "done");
  assert.equal(view.postureState, "done");
  assert.equal(view.countdownValue, 3);
});

test("diagnostics tell the user when no person is visible", () => {
  const diagnostics = resolveStartupDiagnostics({
    phase: "recognizing",
    confidence: 0,
    jointAngle: null,
  });

  assert.equal(diagnostics.personLabel, "未检测");
  assert.equal(diagnostics.jointLabel, "未入镜");
  assert.match(diagnostics.guidance, /未检测到人体/);
});

test("diagnostics distinguish poor visibility from a missing joint", () => {
  const lowVisibility = resolveStartupDiagnostics({
    phase: "recognizing",
    confidence: 0.3,
    jointAngle: 120,
  });
  assert.match(lowVisibility.guidance, /画面不够清晰/);

  const missingJoint = resolveStartupDiagnostics({
    phase: "recognizing",
    confidence: 0.8,
    jointAngle: null,
  });
  assert.match(missingJoint.guidance, /关键关节未入镜/);
});

test("diagnostics confirm when the pose is locked for countdown", () => {
  const diagnostics = resolveStartupDiagnostics({
    phase: "countdown",
    confidence: 0.82,
    jointAngle: 126,
  });

  assert.equal(diagnostics.personLabel, "已检测");
  assert.equal(diagnostics.jointLabel, "已入镜");
  assert.equal(diagnostics.guidance, "姿态已锁定，请保持站位");
});
