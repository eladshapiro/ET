import numpy as np

import send_to_eyestar
import time

print()
print('Need to run eyestar_demo_server.py')

url = 'tcp://*:30000'
eyestar_data_queue, publisher_thread = send_to_eyestar.start_publisher_thread(url)

i = 0
max_iterations = 50

sendTime = []

while i < max_iterations:
    BOX = [100, 150, 200, 250]
    Type = 'Contain'
    Cam = 2
    idx = i
    pred = [0.999, 0, 0]
    Thermal = 1
    time_stamp = time.time()

    start = time.perf_counter()
    # Add detection data and send in a single line
    send_to_eyestar.send_tracking_data(eyestar_data_queue, send_to_eyestar.TrackingData(
        BOX=BOX,
        Type=Type,
        Cam=Cam,
        idx=idx,
        pred=pred,
        Thermal=Thermal,
        time_stamp=time_stamp
    ))
    # print((time.perf_counter() - start) * 10 ** 6)

    # Simulate sending novelty data
    send_to_eyestar.send_novelty_data(eyestar_data_queue, send_to_eyestar.NoveltyData(
        novelty_type='Type1',
        description='Novelty Description',
        location='Novelty Location',
        time_stamp=time_stamp
    ))

    sendTime.append(round((time.perf_counter() - start) * 10 ** 6))

    i += 1
    time.sleep(0.01)

print(f'Average process time for sending: {np.mean(sendTime)} usec.')

# Signal the publisher thread to exit
send_to_eyestar.signal_publisher_thread_exit(eyestar_data_queue)

# Optionally, you can join the thread to wait for it to finish
send_to_eyestar.join_publisher_thread(publisher_thread)
