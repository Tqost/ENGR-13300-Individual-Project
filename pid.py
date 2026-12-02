"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    This is the PID Controller in a User Defined Function for the ENGR 133 Individual Project.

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


def pid_controller(
        kp,             # The proportional gain
        ki,             # The derivative gain
        kd,             # The integral gain
        pv,             # The process variable, the "starting point" in a sense
        sp,             # The set point, the "goal" of the 
        prev_error,     # Previous Error, used for the derivative calculations
        integral,       # The integral, used over many calls of pid_controller to create integral term
        dt              # Change in time
):
    # Calculates error between setpoint and process variable
    error = sp - pv

    # Adds error to integral
    integral += error * dt

    # Calculates derivative
    derivative = (error - prev_error) / dt

    # Creates control variable from PID settings.
    control = kp * error + ki * integral + kd * derivative

    # Returns control, error, and integral for later use
    return control, error, integral