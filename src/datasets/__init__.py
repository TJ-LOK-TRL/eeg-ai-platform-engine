# src/datasets/__init__.py

from src.datasets.motor_imagery import BCICompIV2a
from src.datasets.motor_imagery import PhysionetMI
from src.datasets.motor_imagery import Cho2017
from src.datasets.motor_imagery import BNCIHorizon2014002
from src.datasets.motor_imagery import BNCI2014004
from src.datasets.motor_imagery import Schirrmeister2017
from src.datasets.motor_imagery import Lee2019MI
from src.datasets.motor_imagery import BNCI2015001
from src.datasets.motor_imagery import Stieger2021
from src.datasets.motor_imagery import Zhou2016MI
from src.datasets.motor_imagery import AlexMotorImagery
from src.datasets.motor_imagery import Kumar2024MI

from src.datasets.imagined_speech import Chisco
from src.datasets.imagined_speech import FEIS
from src.datasets.imagined_speech import InnerSpeech
from src.datasets.imagined_speech import KaraOne
from src.datasets.imagined_speech import KumarImagedSpeechCharacter, KumarImagedSpeechDigit, KumarImagedSpeechImage
from src.datasets.imagined_speech import RekrutRobot


__all__ = [
    # Motor imagery
    'BCICompIV2a',
    'PhysionetMI',
    'Cho2017',
    'BNCIHorizon2014002',
    'BNCI2014004',
    'Schirrmeister2017',
    'Lee2019MI',
    'BNCI2015001',
    'Stieger2021',
    'GrosseWentrup2009MI',
    'AlexMotorImagery',
    'Zhou2016MI',
    'Kumar2024MI',

    # Imagined speech
    'Chisco',
    'FEIS',
    'InnerSpeech',
    'KaraOne',
    'KumarImagedSpeechCharacter',
    'KumarImagedSpeechDigit',
    'KumarImagedSpeechImage',
    'RekrutRobot',
]