import sys

import psutil
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time
import datetime
import json
import os
from matplotlib.widgets import Button

with open('basePath.txt', 'r') as file:
    mainFolder = file.readline().strip()

folderName = 'realTime'

resultsDir = os.path.join(mainFolder, 'outResults', folderName)

pidsFilename = os.path.join(resultsDir, 'processes_IDs.txt')

with open(pidsFilename, 'r') as json_file:
    process_dict = json.load(json_file)

process_dict['Total Memory'] = 0

# Initialize empty dictionaries to store data points for memory usage of specific processes
process_memory_usage = {}

# Initialize empty lists to store timestamps
timestamps = []

def on_button_clicked(event):
    print('Button clicked!')

_minimized_once = False

def update_data(i):
    global timestamps, process_memory_usage, timestamps, _minimized_once

    # Minimize on first update (after plt.show() has mapped the window)
    if not _minimized_once:
        _minimized_once = True
        try:
            plt.gcf().canvas.manager.window.iconify()
        except Exception:
            pass

    # Get current timestamp in seconds
    current_timestamp = time.time()
    timestamps.append(current_timestamp)

    # Clear previous plot
    # plt.clf()

    # Define colors for subplots
    colors = ['blue', 'orange', 'purple', 'green']  # Specify colors for each subplot

    sorted_processes = sorted(process_dict.items(), key=lambda x: x[1])

    # Plot memory usage for each process
    # for index, (process_name, pid) in enumerate(process_dict.items(), start=1):
    for index, (process_name, pid) in enumerate(sorted_processes):
        if pid in process_memory_usage:
            try:
                if pid == 0:
                    memory_usage = psutil.virtual_memory().used / (1024 * 1024)
                else:
                    memory_usage = process_memory_usage[pid]['process'].memory_info().rss / (1024 ** 2)  # Convert to MB

                process_memory_usage[pid]['data'].append(memory_usage)

                if index == 0:
                    ax = plt.subplot(3, 1, 1)
                elif index == 1:
                    ax = plt.subplot(3, 1, 2)
                else:
                    ax = plt.subplot(3, 1, 3)

                if index < 3:
                    ax.clear()  # Clear the subplot

                ax.plot(timestamps, process_memory_usage[pid]['data'], label=f"{process_name} Memory Usage (MB)",
                        color=colors[index - 1])


                ax.set_ylabel('Usage (MB)')
                ax.tick_params(axis='x',
                               labelbottom=index == len(process_dict) - 1)  # Show x-axis labels only for the bottom subplot
                if index == len(process_dict) - 1:  # Set x-axis labels only for the last subplot
                    ax.xaxis.set_major_formatter(
                        plt.FuncFormatter(
                            lambda value, _: datetime.datetime.fromtimestamp(value).strftime('%m-%d %H:%M:%S')))
                    plt.xticks(rotation=25)
                ax.legend()
                ax.grid(True)
            except:
                sys.exit()
        else:
            print(f"Process with PID {pid} does not exist.")

    plt.savefig(f'memory_resources_output.png')

def reset_history(event):
    global process_memory_usage, timestamps
    ani.event_source.stop()
    process_memory_usage = {}
    timestamps = []
    monitor_processes(process_dict)
    ani.event_source.start()


def monitor_processes(process_dict):
    global process_memory_usage
    for process_name, pid in process_dict.items():
        if pid != 0:
            try:
                process = psutil.Process(pid)
                process_memory_usage[pid] = {'process': process, 'data': []}
            except psutil.NoSuchProcess:
                print(f"Process with PID {pid} does not exist.")
        else:
            process_memory_usage[pid] = {'process': 0, 'data': []}


if __name__ == "__main__":

    # Monitor specified processes
    monitor_processes(process_dict)

    # Create a figure
    fig = plt.figure()

    button_ax = fig.add_axes([0.9, 0.01, 0.09, 0.05])  # [left, bottom, width, height]
    button = Button(button_ax, 'Clear')
    button.on_clicked(reset_history)

    plt.subplots_adjust(bottom=0.2, top=0.95)

    # Use FuncAnimation to continuously update the plot
    ani = FuncAnimation(fig, update_data, interval=1000,
                        cache_frame_data=False)  # Update every second (1000 milliseconds)

    plt.show()
