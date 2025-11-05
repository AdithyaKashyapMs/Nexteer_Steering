import pygame
import pandas as pd
import numpy as np
import random

pygame.init()
WIDTH, HEIGHT = 600, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Drowsy Steering Data Recorder")

# 🎨 Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
clock = pygame.time.Clock()

angle = 0
prev_angle = 0
data = []
running = True

print("⚠️ Drowsy Data Mode")
print("Use LEFT/RIGHT for random jerks. SPACE = record, Q = quit.")
print("🧠 The wheel will slowly return to center (simulating sleepy correction).")

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    keys = pygame.key.get_pressed()

    # 💫 erratic left/right movements
    if keys[pygame.K_LEFT]:
        angle -= random.randint(3, 7)  # bigger sudden moves
    if keys[pygame.K_RIGHT]:
        angle += random.randint(3, 7)

    # 💤 sleepy drift: slowly return to center when no input
    if not keys[pygame.K_LEFT] and not keys[pygame.K_RIGHT]:
        if angle > 0:
            angle -= 0.5  # drift back
        elif angle < 0:
            angle += 0.5

    # keep within range -180° to +180°
    angle = max(min(angle, 180), -180)

    # calculate delta (change since last frame)
    delta = angle - prev_angle
    prev_angle = angle

    # record sample
    if keys[pygame.K_SPACE]:
        data.append([angle, delta, 1])  # 1 = Drowsy
        print(f"Drowsy movement recorded: angle={angle:.2f}, delta={delta:.2f}")

    # quit and save
    if keys[pygame.K_q]:
        running = False

    # 🎡 draw steering wheel
    screen.fill(WHITE)
    pygame.draw.circle(screen, BLACK, (WIDTH//2, HEIGHT//2), 200, 3)
    x = WIDTH//2 + 200 * np.cos(np.radians(angle))
    y = HEIGHT//2 + 200 * np.sin(np.radians(angle))
    pygame.draw.line(screen, RED, (WIDTH//2, HEIGHT//2), (x, y), 5)

    pygame.display.flip()
    clock.tick(30)

pygame.quit()

# 💾 Save dataset
df = pd.DataFrame(data, columns=["angle", "delta", "state"])
df.to_csv("drowsy_data.csv", index=False)
print("✅ Saved drowsy_data.csv with realistic drift and erratic patterns.")
