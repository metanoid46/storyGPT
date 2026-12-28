guess = 2.0
target = 10.0

for step in range(10):
    error = target - guess
    guess = guess + 0.5 * error
    print("step", step, "guess", guess)
