"""Language-model answers for the six tasks of the paper, in the JSON format NARRATE expects.

They are NOT produced by a model at run time:
* clean: NOT our work. The plan and the formulations of its four movements were transcribed from the
  screen recording of the NARRATE authors on their project page,
  https://narrate-mpc.github.io/media/videos/ui_clean_plate.mp4 (the paper uses GPT-4; the recording does
  not name the model). `sponge` and `plate` became `sponge.position` and `plate.position`, and
  `close gripper` became `close_gripper()`, the syntax of the released code. We found no licence for the
  recording, so the authors decide whether this text stays here;
* the other five: written by hand for this replication, following the rules and examples of
  prompts/prompts.py (cook steak also follows Fig. 4 of the paper). Those of wet and steak were adjusted
  on the same fixed scene on which the demo runs them.

Each step is (subtask, optimisation); gripper commands have no optimisation.
"""

CLOSE = ("close_gripper()", None)
OPEN = ("open_gripper()", None)


def opt(objective, ineq=(), eq=()):
    return {"objective": objective, "equality_constraints": list(eq), "inequality_constraints": list(ineq)}


def _pick(cube, avoid):
    text = f"move gripper to {cube}"
    if avoid:
        text += " and avoid collisions with " + ", ".join(avoid)
    ineq = [f"{cube}.size*0.85 - ca.norm_2(x - {cube}.position)"]
    ineq += [f"{a}.size - ca.norm_2(x - {a}.position)" for a in avoid]
    return text, opt(f"ca.norm_2(x - {cube}.position)**2", ineq)


def _place(target, near, text):
    ineq = [f"{n}.size*0.85 - ca.norm_2(x - {n}.position)" for n in near]
    return text, opt(f"ca.norm_2(x - ({target}))**2", ineq)


def stack():
    steps, done = [], ["blue_cube"]
    for cube in ("green_cube", "orange_cube", "red_cube"):
        top = done[-1]
        steps += [
            _pick(cube, done),
            CLOSE,
            _place(f"{top}.position + np.array([0, 0, {top}.size])", done,
                   f"move gripper above {top} and avoid collisions with " + ", ".join(done)),
            OPEN,
        ]
        done.append(cube)
    return steps


def pyramid():
    return [
        _pick("red_cube", ["blue_cube"]),
        CLOSE,
        _place("blue_cube.position + np.array([blue_cube.size, 0, 0])", ["blue_cube"],
               "move gripper right in front of blue_cube and avoid collisions with blue_cube"),
        OPEN,
        _pick("green_cube", ["blue_cube", "red_cube"]),
        CLOSE,
        _place("(blue_cube.position + red_cube.position)/2 + np.array([0, 0, blue_cube.size])",
               ["blue_cube", "red_cube"],
               "move gripper above the middle of blue_cube and red_cube and avoid collisions with both"),
        OPEN,
    ]


def letter_l():
    # corner: blue; long side along x (green, orange), short side along y (red)
    steps, done = [], ["blue_cube"]
    for cube, off in (("green_cube", "[0.08, 0, 0]"), ("orange_cube", "[0.16, 0, 0]"),
                      ("red_cube", "[0, 0.08, 0]")):
        steps += [
            _pick(cube, done),
            CLOSE,
            _place(f"blue_cube.position + np.array({off})", done,
                   f"move gripper to blue_cube + {off} and avoid collisions with " + ", ".join(done)),
            OPEN,
        ]
        done.append(cube)
    return steps


def clean():
    # transcribed from the authors' screen recording, see the top of this file
    return [
        ("move the gripper to the sponge", opt("ca.norm_2(x - sponge.position)**2")),
        CLOSE,
        ("move the gripper upwards 0.05m", opt("ca.norm_2(x - (x0 + np.array([0, 0, 0.05])))**2")),
        ("move the gripper 0.02m above the plate avoiding collision with the plate",
         opt("ca.norm_2(x - (plate.position + np.array([0, 0, 0.02])))**2",
             ["0.05 - ca.norm_2(x[0:2] - plate.position[0:2])"])),
        ("move the gripper in circular motion over the plate",
         opt("ca.norm_2(x - (plate.position + np.array([0.05*np.cos(t), 0.05*np.sin(t), 0])))**2")),
    ]


def _avoid(robot, name):
    return f"{name}.size - ca.norm_2(x_{robot} - {name}.position)"


def wet():
    return [
        ("left robot: move gripper 0.1m above the sponge. right robot: move gripper 0.1m above the container_handle",
         opt("ca.norm_2(x_left - (sponge.position + np.array([0, 0, 0.1])))**2"
             " + ca.norm_2(x_right - (container_handle.position + np.array([0, 0, 0.1])))**2",
             [_avoid("left", "sponge"), _avoid("right", "container")])),
        ("left robot: move gripper to the sponge and avoid collisions with it. "
         "right robot: move gripper to the container_handle and avoid collisions with it",
         opt("ca.norm_2(x_left - sponge.position)**2 + ca.norm_2(x_right - container_handle.position)**2",
             [_avoid("left", "sponge"), _avoid("right", "container_handle")])),
        ("left robot: close_gripper(). right robot: close_gripper()", None),
        ("left robot: move gripper 0.15m above the container. right robot: do nothing",
         opt("ca.norm_2(x_left - (container.position + np.array([0, 0, 0.15])))**2"
             " + ca.norm_2(x_right - x0_right)**2",
             [_avoid("left", "container")])),
        ("left robot: keep the sponge 0.15m above the container. right robot: move the container to the sink",
         opt("ca.norm_2(x_left - (container.position + np.array([0, 0, 0.15])))**2"
             " + ca.norm_2(x_right - (sink.position + container_handle.position - container.position))**2",
             ["0.1**2 - ca.norm_2(x_left - x_right)**2"])),
    ]


KEEP_DISTANCE = "ca.norm_2(x0_left - x0_right)**2 - ca.norm_2(x_left - x_right)**2"


def _pan_to_burner(height):
    shift = f"burner_plate.position - (x0_left + x0_right)/2 + np.array([0, 0, {height}])"
    return " + ".join(f"ca.norm_2(x_{r} - (x0_{r} + {shift}))**2" for r in ("left", "right"))


def steak():
    return [
        ("left robot: move gripper to pan_handle_left and avoid collisions with it. "
         "right robot: move gripper to pan_handle_right and avoid collisions with it",
         opt("ca.norm_2(x_left - pan_handle_left.position)**2 + ca.norm_2(x_right - pan_handle_right.position)**2",
             [_avoid("left", "pan_handle_left"), _avoid("right", "pan_handle_right")])),
        ("left robot: close_gripper(). right robot: close_gripper()", None),
        ("both robots: move 0.1m upwards, keep the distance of the robots constant",
         opt("ca.norm_2(x_left - (x0_left + np.array([0, 0, 0.1])))**2"
             " + ca.norm_2(x_right - (x0_right + np.array([0, 0, 0.1])))**2", eq=[KEEP_DISTANCE])),
        ("both robots: move the pan 0.1m above the burner_plate, keep the distance of the robots constant",
         opt(_pan_to_burner(0.1), eq=[KEEP_DISTANCE])),
        ("both robots: lower the pan on the burner_plate, keep the distance of the robots constant",
         opt(_pan_to_burner(0.0), eq=[KEEP_DISTANCE])),
        ("left robot: open_gripper(). right robot: open_gripper()", None),
        ("left robot: move gripper 0.1m above the steak. right robot: move gripper 0.1m upwards",
         opt("ca.norm_2(x_left - (steak.position + np.array([0, 0, 0.1])))**2"
             " + ca.norm_2(x_right - (x0_right + np.array([0, 0, 0.1])))**2")),
        ("left robot: move gripper to the steak and avoid collisions with it. right robot: do nothing",
         opt("ca.norm_2(x_left - steak.position)**2 + ca.norm_2(x_right - x0_right)**2",
             ["steak.size*0.85 - ca.norm_2(x_left - steak.position)"])),
        ("left robot: close_gripper(). right robot: do nothing", None),
        ("left robot: move gripper 0.2m upwards. right robot: do nothing",
         opt("ca.norm_2(x_left - (x0_left + np.array([0, 0, 0.2])))**2 + ca.norm_2(x_right - x0_right)**2")),
        ("left robot: move gripper 0.1m above the pan and avoid collisions with the pan. right robot: do nothing",
         opt("ca.norm_2(x_left - (pan.position + np.array([0, 0, 0.1])))**2 + ca.norm_2(x_right - x0_right)**2",
             [_avoid("left", "pan")])),
        ("left robot: open_gripper(). right robot: do nothing", None),
    ]


# name -> (environment, query of the paper, answers, paper success rate [%] of NARRATE, of NARRATE without constraints)
TASKS = {
    "stack": ("Cubes", "stack all cubes on top of the blue one", stack, 92, 50),
    "l_shape": ("Cubes", "write the letter L flat on the table", letter_l, 58, 24),
    "pyramid": ("Cubes", "build a pyramid with red and blue cube at the base", pyramid, 76, 32),
    "clean": ("CleanPlate", "clean the pan with the sponge", clean, 62, 64),
    "wet": ("Sponge", "move the sponge to the sink with the left robot but since it's wet make sure not to "
                      "drop water using the pan", wet, 68, 64),
    "steak": ("CookSteak", "cook the steak", steak, 30, 0),
}
