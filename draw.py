import tkinter as tk
import numpy as np
from network import forward, load, a

load("model.npz")

SIZE = 280                       # window size in pixels
R = 11                           # brush radius
grid = np.zeros((SIZE, SIZE))    # our copy of the drawing: 0 empty, 1 drawn
last = None                      # previous mouse position

def dot(x, y):
    canvas.create_oval(x - R, y - R, x + R, y + R, fill="white", outline="white")
    grid[max(0, y - R):max(0, y + R), max(0, x - R):max(0, x + R)] = 1

def on_draw(event):
    global last
    if last is None:
        last = (event.x, event.y)
    x0, y0 = last
    steps = max(abs(event.x - x0), abs(event.y - y0), 1)
    for s in range(steps + 1):   # fill the gap when the mouse moves fast
        dot(x0 + (event.x - x0) * s // steps, y0 + (event.y - y0) * s // steps)
    last = (event.x, event.y)

def on_release(event):
    global last
    last = None
    if grid.any():
        guess = forward(prepare(grid))
        label.config(text=f"{guess}  ({a[-1][guess]:.0%})")

def clear():
    canvas.delete("all")
    grid[:] = 0
    label.config(text="draw a digit")

def prepare(grid):
    # 1. cut out the digit
    ys, xs = np.nonzero(grid)
    crop = grid[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape

    # 2. shrink it so the longer side is 20 pixels
    scale = 20 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = np.zeros((nh, nw))
    for r in range(nh):
        for c in range(nw):
            y0, x0 = r * h // nh, c * w // nw
            y1, x1 = max(y0 + 1, (r + 1) * h // nh), max(x0 + 1, (c + 1) * w // nw)
            small[r, c] = crop[y0:y1, x0:x1].mean()

    # 3. put it in a 28x28 image, with its center of mass in the middle
    cy = small.sum(axis=1) @ np.arange(nh) / small.sum()
    cx = small.sum(axis=0) @ np.arange(nw) / small.sum()
    top = min(max(0, round(14 - cy)), 28 - nh)
    left = min(max(0, round(14 - cx)), 28 - nw)
    img = np.zeros((28, 28))
    img[top:top + nh, left:left + nw] = small
    return img.reshape(784) * 255

window = tk.Tk()
window.title("Digit guesser")
canvas = tk.Canvas(window, width=SIZE, height=SIZE, bg="black")
canvas.pack()
label = tk.Label(window, text="draw a digit", font=("Arial", 24))
label.pack()
tk.Button(window, text="Clear", command=clear).pack()

canvas.bind("<B1-Motion>", on_draw)
canvas.bind("<ButtonRelease-1>", on_release)
window.mainloop()
