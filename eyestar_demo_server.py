import time

import zmq

subscriber_url = 'tcp://127.0.0.1:30000'

def main() -> None:
    ctx = zmq.Context()
    socket = ctx.socket(zmq.SUB)
    socket.connect(subscriber_url)

    socket.setsockopt(zmq.SUBSCRIBE, b'')

    while True:

        json_res = socket.recv_string()
        print(json_res)



if __name__ == '__main__':
    main()