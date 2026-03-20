import tkinter as tk

from tracker_app import TrackerApp


# app entry
def main() -> None:
    # start the window
    root = tk.Tk()
    TrackerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
