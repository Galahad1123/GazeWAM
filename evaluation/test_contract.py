import unittest
import numpy as np
from client import mask_observation, validate_actions
from transport import pack, unpack

class ContractTests(unittest.TestCase):
    def test_wrist_changes_do_not_reach_wire_and_other_channels_survive(self):
        raw = dict(agentview_image=np.ones((256,256,3),np.uint8),
                   robot0_eye_in_hand_image=np.full((256,256,3),123,np.uint8),
                   robot0_eef_pos=np.array([1.,2.,3.]), robot0_eef_quat=np.array([0.,0.,0.,1.]),
                   robot0_gripper_qpos=np.array([.01,.02]), privileged_object_pose=np.ones(7))
        before = pack(mask_observation(raw))
        raw['robot0_eye_in_hand_image'][:] = 217
        self.assertEqual(before, pack(mask_observation(raw)))
        obs = unpack(before)
        self.assertNotIn('privileged_object_pose',obs)
        np.testing.assert_array_equal(obs['agentview_image'],raw['agentview_image'])
        self.assertTrue(np.all(obs['robot0_eye_in_hand_image']==0))
        self.assertTrue(np.all(raw['robot0_eye_in_hand_image']==217))

    def test_reject_invalid_actions(self):
        for actions in (np.zeros((2,7)), np.zeros((10,8)), np.full((10,7),np.nan)):
            with self.assertRaises(ValueError):
                validate_actions(actions,5)
        self.assertEqual(validate_actions(np.ones((16,7)),8).shape,(8,7))

    def test_reject_object_arrays(self):
        with self.assertRaises(TypeError):
            pack(np.array([object()],dtype=object))

if __name__ == '__main__':
    unittest.main()
