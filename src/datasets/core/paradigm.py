from enum import Enum
from typing import Union

MI_PARADIGM       = 'MotorImagery'
IS_PARADIGM       = 'ImaginedSpeech'
CLINICAL_PARADIGM = 'Clinical'

class Paradigm(str, Enum):
    MI = MI_PARADIGM
    motor_imagery = MI_PARADIGM

    IS = IS_PARADIGM
    imagined_speech = IS_PARADIGM

    CLINICAL = CLINICAL_PARADIGM
    clinical = CLINICAL_PARADIGM

    @classmethod
    def parse(cls, value: Union['Paradigm', str]) -> 'Paradigm':
        """A Paradigm from a member, its value ('ImaginedSpeech') or a member name ('IS', 'imagined_speech')."""
        try:
            return cls(value)
        except ValueError:
            return cls[value]
