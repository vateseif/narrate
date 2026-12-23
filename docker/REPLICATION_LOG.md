---
venue: IROS
year: 2024
repo: vateseif__narrate
url: https://github.com/vateseif/narrate
commit: d1ebb14
paper: "NARRATE: Versatile Language Architecture for Optimal Control in Robotics"
languages: Python
ros: none (the ROS code is in vateseif/narrate-ros)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/narrate_demo.py, docker/answers.py, docker/run_llm.sh
base_image: python:3.9-slim-bookworm
gpu_required: "no (optional: Vulkan GPU for the local language model)"
data: "none; simulator fork Safe-panda-gym (41 MB) in the image; optional stand-in model Qwen2.5-Coder-7B-Instruct Q3_K_M (3.8 GB)"
demo: "Six simulation tasks of Table I in PyBullet through the unchanged Simulation, Robot and MPC classes, with recorded (Clean) and hand-written (other five) answers in place of GPT-4; with and without constraints"
run_command: "docker build -t osrr/vateseif__narrate:demo . && docker run --rm osrr/vateseif__narrate:demo"
result: partial
result_detail: "GPT-4 (paid) not used. Control module fed with transcribed (Clean) or hand-written (other five) answers: Stack 10/10, L 10/10, Pyramid 10/10, Clean 1/1, Wet 1/1, Steak 1/1 (same in 2 runs); on a second computer Steak 0/1 and L 8/10, other rounding (AVX-512). Not comparable with the paper's 92/58/76/62/68/30 %. Whole pipeline with a local Qwen2.5-Coder-7B stand-in: 0/28"
fixes: "requirements resolved as of 2024-07-24 with numpy<2; simulator fork pinned by commit tarball; placeholder keys/gpt4.key; GUI rendering off; tiktoken file cached; 25 s subtask limit on simulated time; success checks written (none upstream); llama.cpp server in place of api.openai.com"
image_size: 2.19 GB
build_minutes: 3
work_minutes: 119
date: "2026-12-22"
---

## Summary

NARRATE turns a user query into robot motion in three stages. A Task Planner prompt (TP) splits the query into
subtasks. An Optimization Designer prompt (OD) writes an objective and constraints for each subtask as CasADi
expressions. An MPC runs them on one or two simulated Franka arms. TP and OD use GPT-4, a paid service, and the
repository has no recorded answers.

The replication therefore has two separate parts:

- **A. Control module, no language model.** The upstream simulator loop and MPC run unchanged on the six tasks of
  Table I. The answers for Clean are the authors' own, transcribed from their screen recording. The
  answers for the other five tasks were **written by hand** for this replication. All six tasks succeed on
  the first computer; on a second one Cook Steak fails (see the check below).
- **B. Whole pipeline with a stand-in model.** A free 7B model answers the upstream TP and OD prompts. It runs
  end to end but solves 0 of 28 scenes, and the plans we read are wrong.

Neither part measures the method of the paper, which is GPT-4 plus this controller. The result is **partial**.

## Repository

- `robot.py` (TP, OD, end-of-subtask test), `controller.py` (do-mpc problem; OD strings go through `eval`),
  `llm.py` (HTTP request to `api.openai.com`), `prompts/prompts.py`, `simulation_http.py` (simulator and HTTP
  API), `simulation_local.py` (no server), `gui.py` (Streamlit chat).
- Environments: `vateseif/Safe-panda-gym`, branch `safe_rl-panda-gym`, commit `a8efb17`.
- One commit, no tests, no Docker files, no recorded answers. The success rate is not computed anywhere
  (`is_success` returns False). The two baselines of the paper (Code as Policies, VoxPoser) are not included.

## Steps

1. **Paper.** arXiv 2403.10762. Target: Table I, NARRATE success rate over 50 runs per task.
2. **Answers.** The project page has a screen recording of the chat page for Clean (`ui_clean_plate.mp4`) that
   shows the plan and the formulations of its four movements (the paper uses GPT-4; the recording does not name the
   model). They were transcribed, with `sponge` and `plate` changed to `sponge.position` and `plate.position` and
   `close gripper` to `close_gripper()`, the syntax of the released code. The project page states no licence for the
   recording. No other recorded answers were found.
3. **Criterion, written before the first run.** Part A passes if, in every task, the success rate
   is at least the paper's NARRATE rate: 10 cube scenes per task with seeds 100-109, which were not used during
   development, and one run for each of the three fixed scenes. Part B is only reported.
4. **Image.** `requirements.txt` is mostly unpinned, so it is resolved as of 2024-07-24 (do-mpc 4.6.4, casadi 3.6.5,
   gym 0.23.0, pybullet 3.2.6, numpy 1.26.4). The build worked the first time.
5. **Headless demo.** `docker/narrate_demo.py` creates `simulation_http.Simulation` with `render=False` and calls its
   own handlers (`http_upload_plan`, `http_upload_optimizations`, `http_next_task`) as the web page does. Upstream ends
   a subtask after 25 s of wall time. The demo counts simulated time, and adds the real time of solves above 1 s.
6. **Success checks** follow the text of Sec. V-A and are our own: cube heights and positions; sponge in contact with
   the plate while moving; pan under the sponge until both are over the sink; pan on the burner with the steak in it.
7. **Hand-written answers.** The three cube tasks and Clean worked with their first version (one scene, seed 0). Move
   Wet and Cook Steak needed several versions, tried on **the same fixed scene that is evaluated**:
   - The constraint `0.1 - ca.norm_2(x_left - x_right)` stopped the solver: `NaN detected for output jac_g_x`. The
     initial guess puts both arms at zero, where the derivative of the norm is undefined. The squared form used in the
     prompt examples works. Fig. 4 of the paper shows the form without squares (see the check below).
   - Moving straight to the pan handle pushed the pan away. A first subtask above the object solved it.
   - Lifting the pan and moving sideways at once made it slip. A separate 0.1 m lift solved it.
   - The first height check for Cook Steak was wrong: `burner_plate.position` is 0.13 m above the burner surface. It was
     corrected during development, before the evaluation.
8. **Evaluation A**, twice, 66 runs each: identical results on this computer. Between the two, the rule for solves
   above 1 s was added. The final image was also checked with 2 cube scenes per task.
9. **Evaluation B.** llama.cpp server b13636 with Qwen2.5-Coder-7B-Instruct Q3_K_M on a laptop GPU (Quadro P3000, 4 GB used,
   14 tokens/s). The demo redirects the upstream request to it, sends the text as plain strings and adds a seed.
   30 runs were planned (5 per task); the container was stopped at our limit of 60 minutes, after 28.
   Two Cook Steak runs (scenes 100 and 104) had not finished and are not counted.

## Result

Part A, second evaluation on the first computer (see below for a second computer):

```
[demo] stack    constraints  10/10     100%    92%     32.0    2.01
[demo] l_shape  constraints  10/10     100%    58%     32.0    2.08
[demo] pyramid  constraints  10/10     100%    76%     22.1    1.36
[demo] clean    constraints   1/1      100%    62%     22.7    1.06
[demo] wet      constraints   1/1      100%    68%     20.7    0.83
[demo] steak    constraints   1/1      100%    30%     70.2    2.08
[demo] stack    objective     0/10       0%    50%        -       -
[demo] l_shape  objective     0/10       0%    24%        -       -
[demo] pyramid  objective     0/10       0%    32%        -       -
[demo] clean    objective     1/1      100%    64%     28.7    1.41
[demo] wet      objective     1/1      100%    64%     19.6    0.83
[demo] steak    objective     1/1      100%     0%     86.8    2.21
[demo] RESULT: PASS (control module; criterion: success rate with constraints >= the paper's NARRATE rate in every task)
```

Success rates side by side (Table I of the paper, 50 runs per task):

| Task | Paper, GPT-4 + MPC | A: given answers + MPC | B: Qwen 7B + MPC |
| --- | --- | --- | --- |
| Stack | 92 % | 10/10 (hand-written) | 0/5 |
| L-Shape | 58 % | 10/10 (hand-written) | 0/5 |
| Pyramid | 76 % | 10/10 (hand-written) | 0/5 |
| Clean Plate | 62 % | 1/1 (transcribed) | 0/5 |
| Move Wet | 68 % | 1/1 (hand-written) | 0/5 |
| Cook Steak | 30 % | 1/1 (hand-written) | 0/3 |

These columns do not measure the same thing. Column A removes the planning and code errors of the language model, so
it should be higher than the paper. It shows that the released controller can do the six tasks when the answers are good.

Time and end-effector distance (Table II), successful runs of part A:

| Tasks | Paper: time, distance | Ours: simulated time, distance |
| --- | --- | --- |
| Cubes + Clean | 23±2 s, 1.7±0.2 m | 28.5±5.8 s, 1.8±0.5 m (31 runs) |
| Move Wet | 65±7 s, 1.2±0.1 m | 20.7 s, 0.93 and 0.73 m (left and right arm) |
| Cook Steak | 91±13 s, 2.0±0.2 m | 70.2 s, 2.78 and 1.37 m (left and right arm) |

The paper does not say whether its time includes the GPT-4 requests, or how it combines two arms. Ours has no requests.

**Without constraints** (`objective` rows) the same subtasks fail in all 30 cube scenes: cubes are knocked away, and in
12 of the 20 Stack and Pyramid scenes at least one falls off the table. This agrees in direction with the paper's NARRATE† (50, 24 and 32 %). The numbers are not comparable, because the authors
told that version to go above each object first and our plans do not. Clean, Wet and Steak succeed without constraints;
the paper reports 0 % for Steak in that case.

**Part B.** 27 runs finished their plan without reaching the goal (195 requests). One run (`steak` scene 101) stopped
at the plan: the answer was not complete JSON, and `llm.py:92` then raised `KeyError: 'error'`. The plans are a visible
problem: in `stack` scene 100 the plan moves only one cube, and in `clean` scene 100 it releases the sponge, which ends
up on the floor. The other failures were not classified one by one.

## Check on a second computer

Part A was repeated with the same image recipe on a computer with a newer processor (Intel i7-11700KF, 2 cores for the
container), and the **result was not the same**: Cook Steak failed in both modes, and the L-Shape failed in 2 of 10
scenes. The rates with constraints are then below the paper's for Cook Steak, so the criterion of step 3 is not met there.

| Task (with constraints) | First computer | Second computer | Second computer, AVX-512 code disabled |
| --- | --- | --- | --- |
| Stack | 10/10 | 10/10 | 10/10 |
| L-Shape | 10/10 | **8/10** | 10/10 |
| Pyramid | 10/10 | 10/10 | 10/10 |
| Clean Plate | 1/1 | 1/1 | 1/1 |
| Move Wet | 1/1 | 1/1 | 1/1 |
| Cook Steak | 1/1 | **0/1** | 1/1 |

- **Cause: floating-point rounding.** The numerical libraries choose their code from the instruction set of the
  processor. The results are the same in every repetition on one computer. With the AVX-512 code disabled, all 66 runs of
  the second computer give the table of the first one again (same rates, mean times and distances). With AVX2 and FMA disabled too, Cook
  Steak and scene 103 of the L-Shape fail again. The simulated contacts amplify the small differences.
- **How Cook Steak fails.** The pan reaches the burner, and then the left arm pulls it back to the table when it leaves
  for the steak. This is a weakness of our hand-written answer (the arm does not go straight up first), not of the
  controller. We did not change the answer after seeing this.
- Without constraints, the second computer gives 0/30 in the cube scenes, 1/1 for Clean and Wet and 0/1 for Steak.
- To get the first computer's numbers on a processor with AVX-512, add these options to `docker run`:

```
-e GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX512F,-AVX512VL,-AVX512DQ,-AVX512BW,-AVX512CD -e OPENBLAS_CORETYPE=Haswell
-e "NPY_DISABLE_CPU_FEATURES=AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
```

**The constraint of Fig. 4**, tested alone in the Cook Steak scene (both arms move up 0.1 m, 60 control steps, casadi 3.6.5):

| Constraint | Steps solved | Arms move |
| --- | --- | --- |
| `norm(x0_left - x0_right) - norm(x_left - x_right)`, as in Fig. 4 | 0/60, NaN in the constraint Jacobian | no |
| The same with squared norms, as in the prompt examples | 60/60 | 0.1 m |
| As in Fig. 4, initial guess set from the current robot state | 60/60 | 0.1 m |

`controller.py` calls `set_initial_guess()` (line 111) on a new MPC object whose state is still zero, so both arms start
at the same point. Adding `if hasattr(self, "observation"): self._set_x0(self.observation)` before that line gave
no NaN warning in the whole Cook Steak plan with the Fig. 4 form.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/vateseif__narrate.git
cd vateseif__narrate
docker build -t osrr/vateseif__narrate:demo .

# Part A: 66 runs, about 16 min with 5 cores, no GPU
mkdir -p out
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/out:/out" -e DEMO_OUT=/out osrr/vateseif__narrate:demo
# shorter: -e DEMO_SCENES=2 -e DEMO_MODES=constraints

# Part B: downloads the model (3.8 GB) into models/; 5 scenes per task take over an hour on a small GPU
mkdir -p models out_llm
docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models" -v "$PWD/out_llm:/out" -e DEMO_OUT=/out -e DEMO_SCENES=5 \
  osrr/vateseif__narrate:demo docker/run_llm.sh
```

Each run leaves a `.json` (plan, result, requests), a `_trace.csv`, a `.png` of the final scene and a `.log`.

## Limitations / notes

- GPT-4 was not used, so the paper's success rates were not reproduced. A user with a key can run the upstream way.
- Wet and Steak have one fixed scene and their answers were adjusted on it, so 1/1 only shows that a solution exists.
- Not covered: Code as Policies and VoxPoser, the human feedback study (Fig. 6), and the real robots (Table III).
- Findings in the upstream code, all checked by running it:
  - `gui.py` uses `images/eve.png` and `images/wall-e.png`, which are not in the repository (already reported in
    issue #5). The page fails when it shows the first answer (`Failed to load the provided avatar value as an image`).
  - `simulation_local.py` (`run`, lines 289-290) can skip the first subtask of a plan: the robot counts as busy after
    the reset, `solve_task` returns None, and the counter advances anyway. This happens when the plan arrives less than
    25 s (`TIME_THRESHOLD`) after the start or the last subtask, or is given. With a slower plan the subtask is applied.
    `simulation_http.py` (line 292) advances only after an answer and does not have this problem.
  - `llm.py:92` hides an answer that is not valid JSON behind `KeyError: 'error'` (seen in part B). In the Optimization
    Designer stage the retry of `robot.py` catches it; in the Task Planner stage it stops the request.
  - `robot.py:121` adds "The previous optimization was not feasible" when `i == 0`. This is right after an uploaded
    optimization failed, but without one (the web page) the first request of every subtask also has it. The retry keeps it.
- The NaN of the Fig. 4 form was seen with casadi 3.6.5 and do-mpc 4.6.4. Other versions were not tried, so it may not
  have happened to the authors.
- MPC solve times in the logs were measured with several runs in parallel and are not a speed benchmark.
