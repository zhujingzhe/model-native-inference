import unittest
import torch
from projections import project, compare
from lt_ops import Algo, serialize, deserialize


class ProjectionTests(unittest.TestCase):
    def test_row_shapes_and_values(self):
        x=torch.arange(24,dtype=torch.float64).reshape(1,3,8)
        w=torch.arange(40,dtype=torch.float64).reshape(5,8)
        ref=project(x,w,'row')
        for style in ('native','bmm_row','bmm_col','mm_transposed','chunk2','padq16'):
            self.assertTrue(torch.equal(project(x,w,style),ref),style)
    def test_top1_agreement_is_not_exact_agreement(self):
        x=torch.tensor([[1.,2.]])
        r=compare(x+.1,x)
        self.assertFalse(r['exact']);self.assertTrue(r['top1_equal'])
    def test_algo_serialization_preserves_opaque_bytes(self):
        values=list(range(8));self.assertEqual(serialize(deserialize(values)),values)
    def test_unknown_style_fails(self):
        with self.assertRaises(ValueError):project(torch.ones(1,4),torch.ones(3,4),'unknown')


if __name__=='__main__':unittest.main()
