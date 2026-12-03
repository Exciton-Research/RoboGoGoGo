// Explicit native TD-MPC2/physical-variation qualification through guided training.
process.env.ROBOGOGOGO_TEST_ALGORITHM = "tdmpc2";
process.env.ROBOGOGOGO_TEST_PHYSICAL_VARIATION = "1";
await import("./training-experiment.browser.mjs");
