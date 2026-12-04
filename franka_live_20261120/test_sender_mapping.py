import unittest
from network_sender import Sender
from experiment_mapping import ExperimentMapping,SINGLE,COMBINED,DIRECT,RELATIVE
from protocol import Gate


class SenderMappingTests(unittest.TestCase):
    def sender(self):
        s=Sender.__new__(Sender);s.session='session';s.sequence=0
        return s

    def row(self,profile):
        row=dict(valid=True,filtered_shoulder_deg=30.,model_elbow_deg=65.,filtered_elbow_deg=90.,
                 timestamp_s=100000.,mode='LIVE',phase='running',shoulder_zeroed=True,
                 elbow_calibrated=True,calibration_revision=1,mapping_reference_mode='camera')
        row.update(profile.apply(row,20.));return row

    def test_actual_packet_mapping_passes_independent_gate(self):
        for profile,expected in ((ExperimentMapping(SINGLE),90.),
                                 (ExperimentMapping(COMBINED,DIRECT),65.),
                                 (ExperimentMapping(COMBINED,RELATIVE),45.)):
            s=self.sender();gate=Gate();nonce=gate.challenge(s.session,10.)['nonce']
            packet=s.packet_for_record(self.row(profile),nonce,100000.05)
            frame=gate.accept(packet,10.02)
            self.assertEqual(frame['elbow_deg'],expected)
            self.assertEqual(frame['raw']['raw_model_elbow_deg'],65.)

    def test_preparation_demo_and_missing_calibration_send_nothing(self):
        for overrides in (dict(phase='capture_ninety'),dict(mode='DEMO'),
                          dict(shoulder_zeroed=False),dict(elbow_calibrated=False)):
            row=self.row(ExperimentMapping());row.update(overrides)
            self.assertIsNone(self.sender().packet_for_record(row,'nonce',100000.05))

    def test_stale_frame_is_invalid_not_refreshed(self):
        packet=self.sender().packet_for_record(self.row(ExperimentMapping()),'nonce',100001.01)
        self.assertFalse(packet['valid']);self.assertEqual(packet['source_timestamp_s'],100000.)
