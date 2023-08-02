from pyfirmata import Arduino,SERVO,util
from time import sleep
port = '/dev/ttyACM0'
pin= 10
board=Arduino(port)
board.digital[pin].mode=SERVO
pos =0
def rotateservo(pin,angle):
    board.digital[pin].write(angle)
    sleep(0.015)

if __name__ == '__main__':
    while True:
        while True:


            rotateservo(10,0)



