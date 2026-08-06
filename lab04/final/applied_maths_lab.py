# provides applied_maths_lab, a library with classes that make talking to Quanser hardware a bit easier.
#
# currently, this code is incomplete and only considers the Qube Servo3
#
# # Requirements for home-use
#
# You need the [Python-Only Quanser Interactive Labs](https://qlabs.quanserdocs.com/en/latest/Get%20Started.html#installation-set-up) from quanser to talk to the Qube Servo3 via USB. Follow this link for documentation about the API and for installation. After downloading and installing, you may need to `pip install` the wheel files that came with the installation into your virtual environment / into sagemath. Again, this is described in the installation instructions and can look like
# ```bash
# python3 -m pip install --upgrade --find-links /opt/quanser/python /opt/quanser/python/quanser_api*
# or
# sage --pip install --upgrade --find-links /opt/quanser/python /opt/quanser/python/quanser_api*
# ```
#
# There is also [documentation specific to the Qube Servo3](https://docs.quanser.com/quarc/documentation/net/html/qube_servo3_usb.html), including specs.
#
#

VERSION = '2024-05-30 (limited Servo3 support only)'

from quanser.hardware import HIL, HILError, Clock
import math
import array as arr
import contextlib
import numpy as np

class Servo3(contextlib.AbstractContextManager):
    board_type = "qube_servo3_usb"
    board_identifier = "0"
    analog_channels  = arr.array("i", [0])                      # motor voltage (V)
    digital_channels = arr.array("i", [0])                      # motor enable
    other_channels   = arr.array("i", [11000, 11001, 11002])    # LED red, green and blue

    encoder_channels = arr.array("i", [0, 1])
    num_encoder_channels = len(encoder_channels)
    encoder_buffer  = np.array([0, 0], dtype=np.int32)
    
    num_analog_channels  = len(analog_channels)
    num_digital_channels = len(digital_channels)
    num_other_channels   = len(other_channels)

    voltages = arr.array("d", [0.0] * num_analog_channels)  # 0V to motor
    states   = arr.array("b", [1] * num_digital_channels)   # disable motor
    values   = arr.array("d", [0.0, 0.0, 0.0])              # red, green, blue components
    
    def LED(self, red = 0.0, green=0.0, blue=0.0):
        # control RGB value (all within 0 to 1)
        try:
            self.values[0]   = red
            self.values[1]   = green
            self.values[2]   = blue
            self.card.write(self.analog_channels, self.num_analog_channels, 
                       None, 0,
                       self.digital_channels, self.num_digital_channels,
                       self.other_channels, self.num_other_channels,
                       self.voltages, 
                       None, 
                       self.states, 
                       self.values)
        except HILError as ex:
            print("Unable to write channels. %s" % ex.get_error_message())


    def motor(self, voltage=0.0):
        # control motor voltage
        try:
            card = self.card
            self.voltages[0] = voltage   # set motor voltage to zero
            card.write(self.analog_channels, self.num_analog_channels, 
                       None, 0,
                       self.digital_channels, self.num_digital_channels,
                       self.other_channels, self.num_other_channels,
                       self.voltages, 
                       None, 
                       self.states, 
                       self.values)
        except HILError as ex:
            print("Unable to write channels. %s" % ex.get_error_message())

    
    def read_encoder(self, encoder_id=0, return_type:str='radians'):
        # return encoder values fractional revolutions, as radians, or as degrees
        self.card.read_encoder(self.encoder_channels, self.num_encoder_channels, self.encoder_buffer)
        if return_type.lower() == 'radians':
            return 2*math.pi/512/4*self.encoder_buffer[encoder_id]
        elif return_type.lower() == 'degrees':
            return 360/512/4*self.encoder_buffer[encoder_id]
        else:
            return self.encoder_buffer[encoder_id]/2048 

            
    def __enter__(self):
        try:
            self.card = HIL()
            self.card.open(self.board_type, self.board_identifier)
            self.voltages[0] = 0.0   # set motor voltage to zero
            self.states[0]   = 1     # turn motor on
            self.values[0]   = 0
            self.values[1]   = 0
            self.values[2]   = 0
    
            self.card.write(self.analog_channels, self.num_analog_channels, 
                       None, 0,
                       self.digital_channels, self.num_digital_channels,
                       self.other_channels, self.num_other_channels,
                       self.voltages, 
                       None, 
                       self.states, 
                       self.values)

            # reset both encoders to values of 0
            self.card.set_encoder_counts(self.encoder_channels, self.num_encoder_channels, np.array([0, 0], dtype=np.int32))
            
            return self
        except HILError as e:
            print(f"Unable to open the card {self.board_type}.", e.get_error_message())
            return None

    def __exit__(self, *exc):        
        # Stop the motor and turn the LED off
        #
        # exc is a list of three Nones, perhaps referring to possible exceptions?
        try:
            self.voltages[0] = 0.0   # set motor voltage to zero
            self.states[0]   = 0     # turn motor off
            self.values[0]   = 0
            self.values[1]   = 0
            self.values[2]   = 0
    
            self.card.write(self.analog_channels, self.num_analog_channels, 
                       None, 0,
                       self.digital_channels, self.num_digital_channels,
                       self.other_channels, self.num_other_channels,
                       self.voltages, 
                       None, 
                       self.states, 
                       self.values)
            self.card.close()
        except HILError as e:
            print(e.get_error_message())        
        return None


print(f'Loaded applied_maths_lab v{VERSION}.')

