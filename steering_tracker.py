import pygame
import pandas as pd
import numpy as np

pygame.init()
WIDTH, HEIGHT = 600, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Normal Steering Data Recorder")

# 🎨 Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
clock = pygame.time.Clock()

angle = 0
prev_angle = 0
data = []
running = True

print("🟢 Move LEFT/RIGHT smoothly (like normal driving).")
print("Press SPACE to record data point, Q to quit.")

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]:
        angle -= 2
    if keys[pygame.K_RIGHT]:
        angle += 2

    # 🌀 Auto-return to center when no key is pressed
    if not (keys[pygame.K_LEFT] or keys[pygame.K_RIGHT]):
        if angle > 0:
            angle -= 1
        elif angle < 0:
            angle += 1

    # 🔁 Calculate steering change
    delta = angle - prev_angle
    prev_angle = angle

    # 💾 Record sample when SPACE is pressed
    if keys[pygame.K_SPACE]:
        data.append([angle, delta, 0])  # 0 = Normal
        print(f"Normal movement recorded: angle={angle:.2f}, delta={delta:.2f}")

    # ❌ Quit key
    if keys[pygame.K_q]:
        running = False

    # 🎡 Draw steering wheel
    screen.fill(WHITE)
    pygame.draw.circle(screen, BLACK, (WIDTH//2, HEIGHT//2), 200, 3)
    x = WIDTH//2 + 200 * np.cos(np.radians(angle))
    y = HEIGHT//2 + 200 * np.sin(np.radians(angle))
    pygame.draw.line(screen, RED, (WIDTH//2, HEIGHT//2), (x, y), 5)

    pygame.display.flip()
    clock.tick(30)

pygame.quit()

# 🧾 Save dataset
df = pd.DataFrame(data, columns=["angle", "delta", "state"])
df.to_csv("normal_data.csv", index=False)
print("✅ Saved normal_data.csv with delta values")
