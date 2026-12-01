# autopilot_sim.py
# Name: Baron Chiang
# Collaborators: None
# Academic integrity statement: (paste the one your course requires)
# Description: Unpowered (glider) RC plane landing simulator. The plane starts
#   at a random position, altitude, and heading, navigates to an approach fix
#   on the runway centerline, then lands. Five PID loops:
#   speed -> pitch command, altitude -> airbrakes, pitch -> elevator,
#   cross-track -> heading command, heading -> bank angle.
#   The plane must touch down on the runway at a target speed before a
#   time limit. Results are plotted and the flight is replayed as an
#   animation with an adjustable playback speed.

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon
from pid import pid_controller

# Physical and runway constants
GRAVITY = 9.81            # m/s^2
DRAG_COEF = 0.00085       # clean drag deceleration = DRAG_COEF * speed^2
BRAKE_DRAG = 5.0          # full airbrakes add this many times the clean drag
STALL_SPEED = 9.0         # m/s, below this the plane stalls
RUNWAY_LENGTH = 300.0     # m
RUNWAY_WIDTH = 20.0       # m
SPEED_TOLERANCE = 2.0     # m/s allowed from the target touchdown speed
GLIDE_ANGLE = np.radians(3)   # glide slope
FIX_DIST = 600.0              # m, approach fix sits on the centerline this far before the threshold
FIX_CAPTURE = 100.0           # m, switch from NAVIGATE to APPROACH inside this distance
PHASE_NAMES = ["NAVIGATE", "APPROACH", "FLARE"]
DT = 0.05                     # s, simulation time step
FRAME_MS = 40                 # ms between animation frames


def get_valid_input(prompt, low, high):
    """Keep asking until the user enters a number between low and high."""
    while True:
        try:
            value = float(input(prompt))
            if low <= value <= high:
                return value
            print(f"Error: enter a value between {low} and {high}.")
        except ValueError:
            print(f"Error: please enter a number between {low} and {high}.")


def wrap_angle(angle):
    """Keep an angle (radians) in the range -pi to pi."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def runway_frame(x, y, runway_heading):
    """Convert world x, y into runway coordinates.
    along = distance along the runway (negative = before the threshold)
    cross = sideways offset from the centerline (positive = left)."""
    along = x * np.cos(runway_heading) + y * np.sin(runway_heading)
    cross = -x * np.sin(runway_heading) + y * np.cos(runway_heading)
    return along, cross


def motion_signals(history, dt):
    """Compute velocity and acceleration signals from the flight history.
    Returns (ground_speed, acceleration, vertical_speed), all in m/s or m/s^2.
    acceleration is the rate of change of airspeed."""
    airspeed = history[:, 6]
    vertical_speed = airspeed * np.sin(history[:, 3])
    if len(history) < 2:
        return airspeed.copy(), np.zeros(len(history)), vertical_speed
    step_dist = np.hypot(np.diff(history[:, 0]), np.diff(history[:, 1]))
    ground_speed = np.concatenate(([step_dist[0]], step_dist)) / dt
    acceleration = np.gradient(airspeed, dt)
    return ground_speed, acceleration, vertical_speed


def random_start(rng, runway_heading, target_speed):
    """Random start around the approach fix, flying in any direction.
    Returns state = [x, y, altitude, pitch, pitch_rate, heading, airspeed]."""
    fix_x = -FIX_DIST * np.cos(runway_heading)
    fix_y = -FIX_DIST * np.sin(runway_heading)

    # Re-roll (instead of exiting) if the spawn is too close to the runway
    while True:
        dist_to_fix = rng.uniform(300, 700)
        bearing = rng.uniform(-np.pi, np.pi)
        x = fix_x + dist_to_fix * np.cos(bearing)
        y = fix_y + dist_to_fix * np.sin(bearing)
        along, _ = runway_frame(x, y, runway_heading)
        if along < -300.0:
            break

    # High enough to reach the fix on the glide slope, plus some extra to lose
    altitude = np.tan(GLIDE_ANGLE) * (dist_to_fix + FIX_DIST) + rng.uniform(0, 25)
    heading = rng.uniform(-np.pi, np.pi)
    return np.array([x, y, altitude, -GLIDE_ANGLE, 0.0, heading, target_speed])


def update_dynamics(state, elevator, bank, airbrake, wind_x, wind_y, dt):
    """Advance the unpowered plane one time step.
    state = [x, y, altitude, pitch, pitch_rate, heading, airspeed], angles in radians.
    airbrake is 0 (retracted) to 1 (fully out)."""
    x, y, altitude, pitch, pitch_rate, heading, airspeed = state

    # Pitch acts like a damped spring pushed by the elevator
    pitch_accel = -2.0 * pitch_rate - 4.0 * pitch + 6.0 * elevator
    pitch_rate += pitch_accel * dt
    pitch += pitch_rate * dt

    # No engine: gravity speeds the plane up when it points down, drag slows it
    drag = DRAG_COEF * airspeed ** 2 * (1.0 + BRAKE_DRAG * airbrake)
    airspeed += (-GRAVITY * np.sin(pitch) - drag) * dt
    airspeed = max(airspeed, 1.0)                 # avoid dividing by zero below

    altitude += airspeed * np.sin(pitch) * dt

    # A banked plane turns
    heading += (GRAVITY / airspeed) * np.tan(bank) * dt
    heading = wrap_angle(heading)

    # Position changes with airspeed along the heading, plus wind
    ground_speed = airspeed * np.cos(pitch)
    x += (ground_speed * np.cos(heading) + wind_x) * dt
    y += (ground_speed * np.sin(heading) + wind_y) * dt

    return np.array([x, y, altitude, pitch, pitch_rate, heading, airspeed])


def simulate_landing(start_state, runway_heading, target_speed, crosswind,
                     time_limit, dt=DT):
    """Fly the landing. Returns (history, log, status).
    history columns: x, y, altitude, pitch, pitch_rate, heading, airspeed
    log columns: target_alt, pitch_cmd, elevator, airbrake, target_speed,
                 heading_cmd, bank, phase number (0 = NAVIGATE, 1 = APPROACH, 2 = FLARE)
    status is TOUCHDOWN, STALL, or TIMEOUT."""
    state = start_state.copy()
    max_steps = int(time_limit / dt)
    history = np.zeros((max_steps, 7))
    log = np.zeros((max_steps, 8))

    # Crosswind blows toward the left side of the runway (positive cross)
    wind_x = -crosswind * np.sin(runway_heading)
    wind_y = crosswind * np.cos(runway_heading)

    glide_angle = GLIDE_ANGLE
    glide_slope = np.tan(glide_angle)
    fix_x = -FIX_DIST * np.cos(runway_heading)
    fix_y = -FIX_DIST * np.sin(runway_heading)
    aim_point = 0.0                                 # where the glide slope meets the ground
    flare_alt = 5.0                                 # m, airbrakes fade out below this

    # Altitude PID: altitude error -> airbrake correction (starting guesses, tune these)
    alt_kp, alt_ki, alt_kd = 0.08, 0.01, 0.1
    alt_integral, alt_prev_error = 0.0, 0.0
    # Airbrake needed to hold the glide slope at the target speed (feedforward)
    brake_trim = (GRAVITY * np.sin(glide_angle) / (DRAG_COEF * target_speed ** 2) - 1.0) / BRAKE_DRAG
    brake_trim = float(np.clip(brake_trim, 0.0, 1.0))

    # Speed PID: speed error -> pitch correction
    speed_kp, speed_ki, speed_kd = 0.04, 0.005, 0.0
    speed_integral, speed_prev_error = 0.0, 0.0

    # Pitch PID: pitch error -> elevator
    pitch_kp, pitch_ki, pitch_kd = 1.0, 0.3, 0.4
    pitch_prev_error = 0.0
    # Start the integral at the elevator that holds the starting pitch
    pitch_integral = 1.5 * start_state[3] / pitch_ki
    max_pitch_cmd = np.radians(12)
    max_elevator = np.radians(25)

    # Cross-track PID: centerline offset -> heading offset
    cross_kp, cross_ki, cross_kd = 0.012, 0.002, 0.0
    cross_integral, cross_prev_error = 0.0, 0.0
    max_intercept = np.radians(30)

    # Heading PID: heading error -> bank angle
    head_kp, head_ki, head_kd = 1.5, 0.0, 0.0
    head_integral, head_prev_error = 0.0, 0.0
    max_bank = np.radians(25)

    phase = "NAVIGATE"
    status = "TIMEOUT"
    steps_flown = 0

    for step in range(max_steps):
        altitude = state[2]
        pitch = state[3]
        heading = state[5]
        airspeed = state[6]
        along, cross = runway_frame(state[0], state[1], runway_heading)
        to_fix_x = fix_x - state[0]
        to_fix_y = fix_y - state[1]
        dist_to_fix = np.hypot(to_fix_x, to_fix_y)

        # Phase changes: NAVIGATE -> APPROACH -> FLARE
        if phase == "NAVIGATE" and dist_to_fix < FIX_CAPTURE:
            phase = "APPROACH"
        if phase == "APPROACH" and altitude < flare_alt:
            phase = "FLARE"

        if phase == "NAVIGATE":
            # Descend along a 3 degree line that runs through the fix
            target_alt = glide_slope * (dist_to_fix + FIX_DIST)
        else:
            target_alt = glide_slope * max(aim_point - along, 0.0)

        # Altitude PID -> airbrakes (too high means more drag)
        if phase != "FLARE":
            alt_error = altitude - target_alt
            brake_corr, alt_integral = pid_controller(
                kp=alt_kp, ki=alt_ki, kd=alt_kd, dt=dt,
                error=alt_error, prev_error=alt_prev_error, integral=alt_integral)
            alt_prev_error = alt_error
            airbrake = brake_trim + brake_corr
        else:
            # Retract the airbrakes smoothly so the sink rate shrinks toward touchdown
            airbrake = brake_trim * altitude / flare_alt
        airbrake = float(np.clip(airbrake, 0.0, 1.0))

        # Speed PID -> pitch command (nose down when too slow)
        speed_error = target_speed - airspeed
        speed_corr, speed_integral = pid_controller(
            kp=speed_kp, ki=speed_ki, kd=speed_kd, dt=dt,
            error=speed_error, prev_error=speed_prev_error, integral=speed_integral)
        speed_prev_error = speed_error
        # Pitch that balances drag at the target speed, plus the PID correction
        trim_drag = DRAG_COEF * target_speed ** 2 * (1.0 + BRAKE_DRAG * airbrake)
        pitch_trim = -np.arcsin(min(trim_drag / GRAVITY, 0.5))
        pitch_cmd = pitch_trim - speed_corr
        if pitch_cmd > max_pitch_cmd:
            pitch_cmd = max_pitch_cmd
        elif pitch_cmd < -max_pitch_cmd:
            pitch_cmd = -max_pitch_cmd

        # Pitch PID -> elevator
        pitch_error = pitch_cmd - pitch
        elevator, pitch_integral = pid_controller(
            kp=pitch_kp, ki=pitch_ki, kd=pitch_kd, dt=dt,
            error=pitch_error, prev_error=pitch_prev_error, integral=pitch_integral)
        pitch_prev_error = pitch_error
        if elevator > max_elevator:
            elevator = max_elevator
        elif elevator < -max_elevator:
            elevator = -max_elevator

        if phase == "NAVIGATE":
            # Point at the fix and keep the cross-track PID quiet
            heading_cmd = np.arctan2(to_fix_y, to_fix_x)
            cross_prev_error = -cross
        else:
            # Cross-track PID -> heading offset (the integral term finds the crab angle)
            cross_error = -cross
            heading_offset, new_cross_integral = pid_controller(
                kp=cross_kp, ki=cross_ki, kd=cross_kd, dt=dt,
                error=cross_error, prev_error=cross_prev_error,
                integral=cross_integral, integral_limit=200.0)
            cross_prev_error = cross_error
            # Only let the integral build near the centerline, to avoid windup
            if abs(cross) < 20.0:
                cross_integral = new_cross_integral
            if heading_offset > max_intercept:
                heading_offset = max_intercept
            elif heading_offset < -max_intercept:
                heading_offset = -max_intercept
            heading_cmd = wrap_angle(runway_heading + heading_offset)

        # Heading PID -> bank angle (always wrap the error!)
        heading_error = wrap_angle(heading_cmd - heading)
        bank, head_integral = pid_controller(
            kp=head_kp, ki=head_ki, kd=head_kd, dt=dt,
            error=heading_error, prev_error=head_prev_error, integral=head_integral)
        head_prev_error = heading_error
        if bank > max_bank:
            bank = max_bank
        elif bank < -max_bank:
            bank = -max_bank

        # Record controller data for the plots
        log[step] = [target_alt, pitch_cmd, elevator, airbrake, target_speed,
                     heading_cmd, bank, PHASE_NAMES.index(phase)]

        state = update_dynamics(state, elevator, bank, airbrake, wind_x, wind_y, dt)

        # End conditions: touchdown first, then stall
        if state[2] <= 0:
            state[2] = 0.0
            history[step] = state
            steps_flown = step + 1
            status = "TOUCHDOWN"
            break
        history[step] = state
        steps_flown = step + 1
        if state[6] < STALL_SPEED:
            status = "STALL"
            break

    return history[:steps_flown], log[:steps_flown], status


def grade_landing(sink_rate):
    """Return a grade based on the sink rate at touchdown (m/s)."""
    if sink_rate < 0.5:
        return "Smooth"
    elif sink_rate < 1.0:
        return "Firm"
    else:
        return "Hard"


def check_landing(status, history, runway_heading, target_speed):
    """Decide whether the landing succeeded.
    Returns (problems, metrics). An empty problems list means success."""
    final = history[-1]
    along, cross = runway_frame(final[0], final[1], runway_heading)
    metrics = {
        "along": along,
        "cross": cross,
        "speed": final[6],
        "sink": -final[6] * np.sin(final[3]),
        "heading_error": abs(np.degrees(wrap_angle(final[5] - runway_heading))),
    }

    problems = []
    if status == "TIMEOUT":
        problems.append("Ran out of time before touching down")
    elif status == "STALL":
        problems.append("Stalled (airspeed fell below the stall speed)")
    else:
        if along < 0:
            problems.append("Landed short of the runway")
        elif along > RUNWAY_LENGTH:
            problems.append("Landed past the end of the runway")
        if abs(cross) > RUNWAY_WIDTH / 2:
            problems.append("Landed off the side of the runway")
        if abs(metrics["speed"] - target_speed) > SPEED_TOLERANCE:
            problems.append("Touchdown speed was outside the allowed range")
        if metrics["heading_error"] > 10:
            problems.append("Not aligned with the runway at touchdown")
        if metrics["sink"] > 1.0:
            problems.append("Hard landing")
    return problems, metrics


def plot_results(history, log, runway_heading, target_speed, dt=DT):
    """Static plots of the flight: targets vs. actual values over time."""
    steps = len(history)
    t = np.arange(steps) * dt
    alt, pitch = history[:, 2], history[:, 3]
    heading, airspeed = history[:, 5], history[:, 6]

    _, cross = runway_frame(history[:, 0], history[:, 1], runway_heading)
    ground_speed, acceleration, vertical_speed = motion_signals(history, dt)
    heading_rel = np.degrees(wrap_angle(heading - runway_heading))
    heading_cmd_rel = np.degrees(wrap_angle(log[:, 5] - runway_heading))

    fig, axes = plt.subplots(5, 2, figsize=(12, 14), sharex=True)

    axes[0, 0].plot(t, alt, label="Altitude")
    axes[0, 0].plot(t, log[:, 0], "--", label="Glide slope target")
    axes[0, 0].set_ylabel("Altitude (m)")
    axes[0, 0].legend()

    axes[0, 1].plot(t, airspeed, label="Airspeed")
    axes[0, 1].plot(t, ground_speed, label="Ground speed")
    axes[0, 1].plot(t, log[:, 4], "--", label="Target speed")
    axes[0, 1].set_ylabel("Velocity (m/s)")
    axes[0, 1].legend()

    axes[1, 0].plot(t, np.degrees(pitch), label="Pitch")
    axes[1, 0].plot(t, np.degrees(log[:, 1]), "--", label="Pitch command")
    axes[1, 0].set_ylabel("Pitch (deg)")
    axes[1, 0].legend()

    axes[1, 1].plot(t, np.degrees(log[:, 2]))
    axes[1, 1].set_ylabel("Elevator (deg)")

    axes[2, 0].plot(t, np.degrees(log[:, 6]))
    axes[2, 0].axhline(0, color="gray")
    axes[2, 0].set_ylabel("Bank angle (deg)")

    axes[2, 1].plot(t, acceleration)
    axes[2, 1].axhline(0, color="gray")
    axes[2, 1].set_ylabel("Acceleration (m/s^2)")

    axes[3, 0].plot(t, log[:, 3] * 100)
    axes[3, 0].set_ylabel("Airbrake (%)")

    axes[3, 1].plot(t, vertical_speed)
    axes[3, 1].set_ylabel("Vertical speed (m/s)")

    axes[4, 0].plot(t, cross)
    axes[4, 0].axhline(0, color="gray")
    axes[4, 0].set_ylabel("Centerline offset (m)")

    axes[4, 1].plot(t, heading_rel, label="Heading")
    axes[4, 1].plot(t, heading_cmd_rel, "--", label="Heading command")
    axes[4, 1].set_ylabel("Heading vs runway (deg)")
    axes[4, 1].legend()

    # Mark where the approach and flare start on every plot
    for code in (1, 2):
        if np.any(log[:, 7] == code):
            mark_time = t[np.argmax(log[:, 7] == code)]
            for ax in axes.flat:
                ax.axvline(mark_time, color="gray", linestyle=":")

    for ax in axes[4]:
        ax.set_xlabel("Time (s)")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle("Landing flight data (dotted lines = approach and flare start)")
    fig.tight_layout()


def animate_landing(history, log, rwy_heading=0.0, rwy_length=RUNWAY_LENGTH,
                    rwy_width=RUNWAY_WIDTH, dt=DT, speed_multiplier=1.0):
    """Replay a finished flight in a top view and a side view.
    speed_multiplier changes only the playback speed (1 = real time)."""
    x, y, alt = history[:, 0], history[:, 1], history[:, 2]
    along, _ = runway_frame(x, y, rwy_heading)
    ground_speed, acceleration, _ = motion_signals(history, dt)
    c, s = np.cos(rwy_heading), np.sin(rwy_heading)

    corners = [(0, -rwy_width / 2), (rwy_length, -rwy_width / 2),
               (rwy_length, rwy_width / 2), (0, rwy_width / 2)]
    runway_pts = [(a * c - b * s, a * s + b * c) for a, b in corners]

    fig, (ax_top, ax_side) = plt.subplots(1, 2, figsize=(12, 5.5))

    ax_top.add_patch(Polygon(runway_pts, color="gray"))
    ax_top.plot(-FIX_DIST * c, -FIX_DIST * s, "g^", label="Approach fix")
    ax_top.legend()
    ax_top.set_xlim(min(x.min(), -rwy_length) - 50, max(x.max(), rwy_length) + 50)
    ax_top.set_ylim(min(y.min(), -rwy_length) - 50, max(y.max(), rwy_length) + 50)
    ax_top.set_aspect("equal")
    ax_top.set_title("Top view")
    top_trail, = ax_top.plot([], [], "b-", linewidth=1)
    top_plane, = ax_top.plot([], [], "ro")

    ax_side.axhline(0, color="gray")
    ax_side.set_xlim(min(along.min(), 0) - 50, max(along.max(), rwy_length) + 50)
    ax_side.set_ylim(-5, alt.max() + 10)
    ax_side.set_title("Side view")
    ax_side.set_xlabel("Distance along runway (m)")
    ax_side.set_ylabel("Altitude (m)")
    side_trail, = ax_side.plot([], [], "b-", linewidth=1)
    side_plane, = ax_side.plot([], [], "ro")

    def update(frame):
        top_trail.set_data(x[:frame], y[:frame])
        top_plane.set_data([x[frame]], [y[frame]])
        side_trail.set_data(along[:frame], alt[:frame])
        side_plane.set_data([along[frame]], [alt[frame]])

        speed = history[frame, 6]
        sink = -speed * np.sin(history[frame, 3])
        phase = PHASE_NAMES[int(log[frame, 7])]
        fig.suptitle(
            f"t = {frame * dt:5.1f} s   alt = {alt[frame]:5.1f} m   "
            f"sink = {sink:4.2f} m/s   brake = {log[frame, 3] * 100:3.0f}%   "
            f"{phase}   (playback {speed_multiplier:g}x)\n"
            f"airspeed = {speed:4.1f} m/s   ground speed = {ground_speed[frame]:4.1f} m/s   "
            f"accel = {acceleration[frame]:5.2f} m/s^2   "
            f"bank = {np.degrees(log[frame, 6]):5.1f} deg")
        return top_trail, top_plane, side_trail, side_plane

    # Playback speed: advance this many simulation steps per animation frame
    frame_step = speed_multiplier * (FRAME_MS / 1000.0) / dt
    frames = np.round(np.arange(0, len(x), frame_step)).astype(int).tolist()
    frames = [min(f, len(x) - 1) for f in frames] + [len(x) - 1]

    fig.tight_layout(rect=(0, 0, 1, 0.9))
    anim = FuncAnimation(fig, update, frames=frames,
                         interval=FRAME_MS, blit=False)
    plt.show()
    return anim


def main():
    runway_deg = get_valid_input("Enter runway heading (0 - 359 deg): ", 0, 359)
    target_speed = get_valid_input("Enter target touchdown speed (12 - 22 m/s): ", 12, 22)
    crosswind = get_valid_input("Enter crosswind (0 - 5 m/s): ", 0, 5)
    time_limit = get_valid_input("Enter time limit to land (60 - 250 s): ", 60, 250)
    seed = int(get_valid_input("Enter random seed (0 = different every run): ", 0, 9999))
    speed_multiplier = get_valid_input("Enter playback speed multiplier (0.25 - 10): ", 0.25, 10)

    runway_heading = wrap_angle(np.radians(runway_deg))
    rng = np.random.default_rng(seed if seed > 0 else None)
    start = random_start(rng, runway_heading, target_speed)

    start_along, start_cross = runway_frame(start[0], start[1], runway_heading)
    start_heading_error = np.degrees(wrap_angle(start[5] - runway_heading))
    print("----- Start conditions -----")
    print(f"Distance along runway axis: {start_along:.0f} m (negative = before threshold)")
    print(f"Offset from centerline: {start_cross:.0f} m")
    print(f"Altitude: {start[2]:.1f} m")
    print(f"Heading vs runway: {start_heading_error:.0f} deg")

    history, log, status = simulate_landing(
        start, runway_heading, target_speed, crosswind, time_limit)
    problems, metrics = check_landing(status, history, runway_heading, target_speed)

    print("----- Landing report -----")
    print(f"Outcome: {status}")
    print(f"Flight time: {len(history) * DT:.1f} s (limit {time_limit:.0f} s)")
    print(f"Speed at end: {metrics['speed']:.1f} m/s (target {target_speed:.1f} m/s)")
    print(f"Sink rate: {metrics['sink']:.2f} m/s")
    print(f"Distance past threshold: {metrics['along']:.1f} m")
    print(f"Offset from centerline: {metrics['cross']:.1f} m")
    print(f"Heading error: {metrics['heading_error']:.1f} deg")
    if status == "TOUCHDOWN":
        print(f"Grade: {grade_landing(metrics['sink'])}")
    if problems:
        print("RESULT: FAILED")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("RESULT: SUCCESS")

    # plot_results() only builds its figure. The plt.show() inside
    # animate_landing() displays both windows.
    plot_results(history, log, runway_heading, target_speed)
    anim = animate_landing(history, log, rwy_heading=runway_heading,
                           speed_multiplier=speed_multiplier)


if __name__ == "__main__":
    main()