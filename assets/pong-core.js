(function (root) {
  "use strict";

  const WIDTH = 476;
  const HEIGHT = 500;
  const SPEED = 2.5;
  const STEP_SECONDS = 1 / 144;
  const MAX_STEPS_PER_TICK = 5;
  const ACTION_LEFT = 0;
  const ACTION_RIGHT = 1;
  const ACTIVATION = Object.freeze({TANH: "tanh", RELU: "relu", SIGMOID: "sigmoid"});
  const architecture = [7, 10, 8, 2];
  const activations = [ACTIVATION.TANH, ACTIVATION.RELU, ACTIVATION.SIGMOID];
  const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

  function validateModel(model) {
    if (!model || model.version !== 1 ||
        JSON.stringify(model.architecture) !== JSON.stringify(architecture) ||
        !/^[a-f0-9]{64}$/.test(model.checkpoint_sha256) ||
        !Array.isArray(model.layers) || model.layers.length !== 3) {
      throw new Error("Unsupported Pong model metadata.");
    }
    model.layers.forEach((layer, index) => {
      const inputs = architecture[index];
      const outputs = architecture[index + 1];
      if (!layer || layer.activation !== activations[index] ||
          !Array.isArray(layer.weight) || layer.weight.length !== outputs ||
          !layer.weight.every(row => Array.isArray(row) && row.length === inputs &&
            row.every(Number.isFinite)) ||
          !Array.isArray(layer.bias) || layer.bias.length !== outputs ||
          !layer.bias.every(Number.isFinite)) {
        throw new Error(`Invalid Pong model layer ${index}.`);
      }
    });
    return model;
  }

  function predict(model, observations) {
    if (observations.length !== 7 || !observations.every(Number.isFinite)) {
      throw new Error("Pong inference requires seven finite observations.");
    }
    let values = observations;
    for (const layer of model.layers) {
      values = layer.weight.map((row, index) => {
        const sum = row.reduce((total, weight, input) => total + weight * values[input], layer.bias[index]);
        if (layer.activation === ACTIVATION.TANH) return Math.tanh(sum);
        if (layer.activation === ACTIVATION.RELU) return Math.max(0, sum);
        return 1 / (1 + Math.exp(-sum));
      });
    }
    return {raw: values, actions: values.map(value => value > 0.5)};
  }

  function observe(state) {
    const {ball, ai} = state;
    const magnitude = Math.hypot(ball.vx, ball.vy);
    return [
      (ball.x - ai.x) / WIDTH,
      (ball.y - ai.y) / HEIGHT,
      (ai.x * 2 - WIDTH) / WIDTH,
      (ball.x * 2 - WIDTH) / WIDTH,
      (ball.y * 2 - HEIGHT) / HEIGHT,
      ball.vx / magnitude,
      ball.vy / magnitude,
    ];
  }

  function serve(state, random) {
    const integer = (low, high) => low + Math.floor(random() * (high - low + 1));
    const sign = () => random() < 0.5 ? -1 : 1;
    const ball = state.ball;
    ball.x = integer(10, WIDTH - 10);
    ball.y = integer(HEIGHT / 2 - 100, HEIGHT / 2 + 100);
    const verticalSign = sign();
    ball.vx = (0.3 + 0.5 * random()) * sign() * 5 * 0.4;
    ball.vy = verticalSign * (5 - Math.abs(ball.vx));
  }

  function createState(random = Math.random) {
    const state = {
      ball: {x: 0, y: 0, vx: 0, vy: 0, width: 12, height: 12},
      ai: {x: WIDTH / 2, y: HEIGHT - 5, width: 80, height: 10},
      cpu: {x: WIDTH / 2, y: 5, width: 80, height: 10},
      scores: {ai: 0, cpu: 0},
      fastForwardCredit: 0,
    };
    serve(state, random);
    return state;
  }

  function moveAI(state, actions) {
    if (actions[ACTION_LEFT] === actions[ACTION_RIGHT]) return;
    state.ai.x = clamp(state.ai.x + (actions[ACTION_LEFT] ? -1 : 1) * Math.max(2, SPEED), 40, WIDTH - 40);
  }

  function integrate(ball) {
    ball.x += ball.vx;
    ball.y += ball.vy;
  }

  function collides(ball, paddle) {
    return Math.abs(ball.x - paddle.x) <= (ball.width + paddle.width) / 2 &&
      Math.abs(ball.y - paddle.y) <= (ball.height + paddle.height) / 2;
  }

  function bounce(state, paddle, isCPU) {
    const ball = state.ball;
    ball.vy *= -1;
    const magnitude = Math.hypot(ball.vx, ball.vy);
    const offset = clamp((ball.x - paddle.x) / (paddle.width / 2), -1, 1);
    const angle = clamp(Math.atan2(ball.vx, Math.abs(ball.vy)) + offset * Math.PI / 6,
      -89 * Math.PI / 180, 89 * Math.PI / 180);
    ball.vx = magnitude * Math.sin(angle);
    ball.vy = magnitude * Math.cos(angle) * (isCPU ? 1 : -1);
    ball.y = paddle.y + (isCPU ? 1 : -1) * (paddle.height + ball.height) / 2;
  }

  function step(state, model, random = Math.random) {
    moveAI(state, predict(model, observe(state)).actions);
    const {ball, cpu} = state;
    if (ball.vy < 0) {
      cpu.x = clamp(cpu.x + clamp((ball.x - cpu.x) * 0.1, -SPEED, SPEED), 40, WIDTH - 40);
    }
    // Match PlayZone's collision-before-integration order, including its nudges.
    if (ball.x + 6 > WIDTH || ball.x - 6 < 0) {
      ball.vx *= -1;
      integrate(ball);
    }
    if (ball.y + 6 > HEIGHT) {
      state.scores.cpu += 1;
      serve(state, random);
    } else if (ball.y - 6 < 0) {
      state.scores.ai += 1;
      serve(state, random);
    }
    if (ball.vy > 0 && collides(ball, state.ai)) bounce(state, state.ai, false);
    if (ball.vy < 0 && collides(ball, cpu)) bounce(state, cpu, true);
    integrate(ball);
  }

  function displayPosition(entity) {
    // Rotate top/bottom training coordinates into left/right display coordinates.
    return {left: entity.y / HEIGHT * 100, top: (1 - entity.x / WIDTH) * 100};
  }

  function fastForwardMultiplier(vx, vy) {
    if (!Number.isFinite(vx) || !Number.isFinite(vy) || (vx === 0 && vy === 0)) {
      throw new Error("Ball velocity must be finite and nonzero for fast-forward.");
    }
    const angle = Math.atan2(Math.abs(vy), Math.abs(vx));
    return 1 + 4 * Math.max(0, 1 - angle / (Math.PI / 6));
  }

  function budgetStep(state, model, random = Math.random) {
    state.fastForwardCredit += 1;
    for (let i = 0; i < MAX_STEPS_PER_TICK; i++) {
      const cost = 1 / fastForwardMultiplier(state.ball.vx, state.ball.vy);
      if (state.fastForwardCredit + 1e-12 < cost) break;
      state.fastForwardCredit = Math.max(0, state.fastForwardCredit - cost);
      step(state, model, random);
    }
  }

  function advance(state, model, elapsed, remainder = 0, random = Math.random) {
    let accumulated = remainder + clamp(elapsed, 0, 0.1);
    while (accumulated >= STEP_SECONDS) {
      budgetStep(state, model, random);
      accumulated -= STEP_SECONDS;
    }
    return accumulated;
  }

  root.PongCore = {WIDTH, HEIGHT, STEP_SECONDS, validateModel, predict, observe,
    createState, moveAI, step, budgetStep, fastForwardMultiplier, displayPosition, advance};
})(globalThis);
