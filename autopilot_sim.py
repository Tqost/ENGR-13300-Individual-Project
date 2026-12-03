"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    This is the autopilot simulator for the ENGR 133 Individual Project.

Assignment Information:
    Assignment:     10.2 Individual Project
    Team ID:        LC5 - 25
    Author:         Baron Chiang, chian163@purdue.edu
    Date:           12/1/2026

Contributors:
    Name, login@purdue [repeat for each]

    My contributor(s) helped me:
    [ ] understand the assignment expectations without
        telling me how they will approach it.
    [ ] understand different ways to think about a solution
        without helping me plan my solution.
    [ ] think through the meaning of a specific error or
        bug present in my code without looking at my code.
    Note that if you helped somebody else with their code, you
    have to list that person as a contributor here as well.

Academic Integrity Statement:
    I have not used source code obtained from any unauthorized
    source, either modified or unmodified; nor have I provided
    another student access to my code.  The project I am
    submitting is my own original work.
"""


import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon
from pid import pid_controller


GRAVITY = 9.81          # Units in m/s^2
DRAG_COEF = 0.00085     # Drag calculated by DRAG_COEF * airspeed^2
AIRBRAKES = 5.0         # Adds this many times of DRAG_COEF to simulate airbrakes
STALL_SPEED = 9.0       # Speed at which plane begins to stall
LIFT_SLOPE = 0.7        # Constant that determines how much lift per radian of heading.


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def dynamics(state, elevator, roll_command, airbrake, wind_x, wind_y, dt):
    # state = [x, y, altitude, pitch_rate, pitch, heading, airspeed, roll_angle, roll_rate, flight_path]
    # Getting varaibles from state
    x, y, altitude, pitch_rate, pitch, heading, airspeed, roll_angle, roll_rate, flight_path = state

    # Change pitch using PID commands
    pitch_accel = -2.0 * pitch_rate - 4.0 * pitch + 6.0 * elevator
    pitch_rate += pitch_accel * dt
    pitch += pitch_rate * dt

    # Change roll using PID commands
    roll_accel = -4.0 * roll_rate - 8.0 * (roll_angle - roll_command)
    roll_rate += roll_accel * dt
    roll_angle += roll_rate * dt

    # Calculate the angle of attack by pitch and flightpath
    angle_of_attack = pitch - flight_path

    # Calculating lift from angle of attack
    lift = LIFT_SLOPE * airspeed**2 * angle_of_attack

    # Calculating drag of aircraft
    drag = DRAG_COEF * airspeed**2 * (1 + AIRBRAKES * airbrake)

    # Airspeed from flight_path and drag subtraction
    airspeed += (-GRAVITY * np.sin(flight_path) - drag) * dt
    airspeed = max(airspeed, 1.0)

    # Changing flightpath from lift and gravity
    flight_path += ((lift * np.cos(roll_angle) - GRAVITY * np.cos(flight_path)) / airspeed) * dt

    # Adding to altitude using airspeed and flightpath
    altitude += airspeed * np.sin(flight_path) * dt

    # Calculate pitch from pitchrate
    pitch += pitch_rate * dt

    # Calculate heading from roll angle and airspeed
    heading += (GRAVITY / airspeed) * np.tan(roll_angle) * dt
    heading = wrap_angle(heading)

    ground_speed = airspeed * np.cos(flight_path)

    x += (ground_speed * np.cos(heading) + wind_x) * dt
    y += (ground_speed * np.sin(heading) + wind_y) * dt

    return np.array([x, y, altitude, pitch_rate, pitch, heading, airspeed, roll_angle, roll_rate, flight_path])


def simulate(start_state, target_speed, time_limit, dt=0.02, step_speed=None, step_time=10.0):
    # Copying start_state to new variable
    state = start_state

    # Getting max steps for the time limit
    max_steps = int(time_limit/dt)

    # Getting a history matrix with a length of max_steps
    history = np.zeros((max_steps, 10))

    # All PID inputs that have happened
    log = np.zeros((max_steps, 2))

    speed_kp, speed_ki, speed_kd = 0.04, 0.005, 0.0

    speed_integral = 0.0

    speed_prev_error = target_speed - state[6]

    pitch_trim = np.radians(0.5)

    max_pitch_command = np.radians(12)

    # Pitch PID settings
    pitch_kp, pitch_ki, pitch_kd = 1.0, 0.3, 0.4

    # Setting the max angle the elevator can go to
    max_elevator = np.radians(25)

    # Seed the integral with the elevator that holds starting pitch
    pitch_integral = (state[4] / 1.5) / pitch_ki

    # First state pitch_prev_error
    pitch_prev_error = pitch_trim - state[4]

    steps_flown = 0
    for step in range(max_steps):
        current_target = target_speed
        if step_speed is not None and step * dt >= step_time:
            current_target = step_speed
        # Speed PID controller
        speed_correction, speed_prev_error, speed_integral = pid_controller(
            kp=speed_kp, 
            ki=speed_ki, 
            kd=speed_kd, 
            pv=state[6], 
            sp=current_target, 
            prev_error=speed_prev_error, 
            integral=speed_integral, 
            dt=dt
        )

        pitch_command = pitch_trim - speed_correction
        pitch_command = float(np.clip(pitch_command, -max_pitch_command,  max_pitch_command))

        # Pitch PID controller
        elevator, pitch_prev_error, pitch_integral = pid_controller(
            kp=pitch_kp, 
            ki=pitch_ki, 
            kd=pitch_kd, 
            pv=state[4], 
            sp=pitch_command, 
            prev_error=pitch_prev_error, 
            integral=pitch_integral, 
            dt=dt
        )

        # Clip the elevator change if it is larger or smaller than the limit
        elevator = float(np.clip(elevator, -max_elevator, max_elevator))

        # Update the state of plane using the dynamics
        state = dynamics(state, elevator, 0.0, 0.0, 0.0, 0.0, dt)

        # Add state to history and the log
        history[step] = state
        log[step] = [pitch_command, elevator]

        # Add one to steps_flown
        steps_flown = step + 1

        # If it hits the ground, stop the simulation
        if state[2] <= 0:
            break

    return history[:steps_flown], log[:steps_flown]


# def main():
#     flight_path = np.radians(-3)
#     pitch = flight_path + np.radians(3.5)

#     start = np.array([0, 0, 100, 0, pitch, 0, 15, 0, 0, flight_path])

#     history, log = simulate(start, target_speed=15.0, time_limit=40, step_speed=18.0, step_time=10.0)
#     t = np.arange(len(history)) * 0.02
#     print(f"Final airspeed: {history[-1, 6]:.2f} m/s (target {log[-1, 2]:.1f})")
#     print(f"Final pitch command: {np.degrees(log[-1, 0]):.2f} deg")


def main():
    flight_path = np.radians(-3)
    pitch = flight_path + np.radians(3.5)
    # state = [x, y, altitude, pitch_rate, pitch, heading, airspeed,
    #          roll_angle, roll_rate, flight_path]
    start = np.array([0, 0, 100, 0, pitch, 0, 15, 0, 0, flight_path])

    # Target 15 m/s, then step to 18 m/s at 10 s
    history, log = simulate(start, target_speed=15.0, time_limit=40,
                            step_speed=18.0, step_time=10.0)

    t = np.arange(len(history)) * 0.02
    print(f"Final airspeed: {history[-1, 6]:.2f} m/s (target {log[-1, 2]:.1f})")
    print(f"Final pitch command: {np.degrees(log[-1, 0]):.2f} deg")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    axes[0, 0].plot(t, history[:, 6], label="Airspeed")
    axes[0, 0].plot(t, log[:, 2], "--", label="Target speed")
    axes[0, 0].set_ylabel("Airspeed (m/s)")
    axes[0, 0].legend()
    axes[0, 1].plot(t, np.degrees(history[:, 4]), label="Pitch")
    axes[0, 1].plot(t, np.degrees(log[:, 0]), "--", label="Pitch command")
    axes[0, 1].set_ylabel("Pitch (deg)")
    axes[0, 1].legend()
    axes[1, 0].plot(t, np.degrees(log[:, 1]))
    axes[1, 0].set_ylabel("Elevator (deg)")
    axes[1, 1].plot(t, history[:, 2])
    axes[1, 1].set_ylabel("Altitude (m)")
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()