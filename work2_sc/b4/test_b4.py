import unittest
import torch
from train_b4 import PairedModel, consistency


class ConsistencyTest(unittest.TestCase):
    def test_teacher(self):
        torch.manual_seed(1)
        net = PairedModel([12,4],3)
        with torch.no_grad():
            net.centers.normal_()
        x = [torch.rand(7,n,requires_grad=True) for n in (12,4)]
        net.eval()
        with torch.no_grad():
            _,ref = net(x)
        net.train()
        self.assertLess(abs(consistency(net,x,ref).item()),1e-6)
        logits = torch.randn(7,3,requires_grad=True)
        q = logits.softmax(1)
        rng = torch.get_rng_state()
        loss = consistency(net,x,q)
        torch.testing.assert_close(loss,(ref*(ref.log()-q.log())).sum(1).mean())
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(net.training)
        loss.backward()
        self.assertGreater(logits.grad.abs().sum().item(),0)
        self.assertTrue(all(v.grad is None for v in x))
        self.assertTrue(all(v.grad is None for v in net.parameters()))


if __name__=='__main__':
    unittest.main()
