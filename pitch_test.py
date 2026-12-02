# test_pitch.py
# Scaffolding only: tests the pitch loop (pitch error -> elevator) on its own.
# Not part of the final submission.

import numpy as np
import matplotlib.pyplot as plt
from pid import pid_controller
from autopilot_sim import dynamics      # change to your dynamics file's name


def pitch_test(kp=1.0, ki=0.3, kd=0.4, dt=0.02, seconds=30.0):
    """Hold a pitch command, then step it at 10 s. Returns (t, history, log)."""
    flight_path = np.radians(-3)
    pitch = flight_path + np.radians(3.5)
    # state = [x, y, altitude, pitch_rate, pitch, heading, airspeed,
    #          roll_angle, roll_rate, flight_path]
    state = np.array([0, 0, 100, 0, pitch, 0, 15, 0, 0, flight_path])

    max_elevator = np.radians(25)
    first_command = np.radians(0.5)
    integral = (pitch / 1.5) / ki if ki > 0 else 0.0   # elevator that holds the start pitch
    prev_error = first_command - pitch                  # avoids a derivative kick on step 0

    steps = int(seconds / dt)
    history = np.zeros((steps, 10))
    log = np.zeros((steps, 2))                          # pitch_command, elevator

    for i in range(steps):
        t = i * dt
        pitch_command = np.radians(0.5) if t < 10 else np.radians(3.0)   # step at 10 s

        elevator, prev_error, integral = pid_controller(
            kp=kp, ki=ki, kd=kd, pv=state[4], sp=pitch_command,
            prev_error=prev_error, integral=integral, dt=dt)
        elevator = np.clip(elevator, -max_elevator, max_elevator)

        state = dynamics(state, elevator, 0.0, 0.0, 0.0, 0.0, dt)
        history[i] = state
        log[i] = [pitch_command, elevator]

        if state[2] <= 0:                               # hit the ground, stop early
            history, log = history[:i + 1], log[:i + 1]
            break

    t = np.arange(len(history)) * dt
    return t, history, log


def plot_pitch_test(t, history, log):
    """Plot pitch tracking, elevator, flight path, and airspeed."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)

    axes[0, 0].plot(t, np.degrees(history[:, 4]), label="Pitch")
    axes[0, 0].plot(t, np.degrees(log[:, 0]), "--", label="Pitch command")
    axes[0, 0].set_ylabel("Pitch (deg)")
    axes[0, 0].legend()

    axes[0, 1].plot(t, np.degrees(log[:, 1]))
    axes[0, 1].set_ylabel("Elevator (deg)")

    axes[1, 0].plot(t, np.degrees(history[:, 9]))
    axes[1, 0].set_ylabel("Flight path (deg)")

    axes[1, 1].plot(t, history[:, 6])
    axes[1, 1].set_ylabel("Airspeed (m/s)")

    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.suptitle("Pitch PID test (command steps at 10 s)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    t, history, log = pitch_test()
    print(f"Pitch just before the step: {np.degrees(history[int(9.9 / 0.02), 4]):.2f} deg (command 0.50)")
    print(f"Pitch at the end: {np.degrees(history[-1, 4]):.2f} deg (command 3.00)")
    print(f"Peak pitch after step: {np.degrees(history[int(10 / 0.02):, 4].max()):.2f} deg")
    plot_pitch_test(t, history, log)