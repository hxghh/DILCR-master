"""Run on the server with python -m unittest test_model."""
import unittest
import torch
from model import PairedModel, targets, mask, cluster_loss


class Checks(unittest.TestCase):
    def test_mask(self):
        x = torch.ones(1000,20)
        gen = torch.Generator().manual_seed(0)
        self.assertTrue(torch.equal(mask(x,0,gen),x))
        y = mask(x,.2,gen)
        self.assertLess(abs(float((y==0).float().mean())-.2),.02)
        self.assertTrue((x==1).all())
        self.assertTrue((mask(torch.eye(10),.99,gen).sum(1)>0).all())

    def test_kl(self):
        q = torch.tensor([[.9,.1],[.45,.55]],requires_grad=True)
        p,w = targets(q,False,.1)
        self.assertFalse(p.requires_grad)
        torch.testing.assert_close(p.sum(1),torch.ones(2))
        torch.testing.assert_close(cluster_loss(q,p,w),(p*(p.log()-q.log())).sum(1).mean())
        _,weights = targets(q,True,.1)
        self.assertGreater(float(weights[0]),float(weights[1]))

    def test_views(self):
        net = PairedModel([9,4],3)
        xs = [torch.rand(5,n) for n in (9,4)]
        net.train()
        q,rec,v,c = net(xs)
        (v+c+sum((x-r).square().mean() for x,r in zip(xs,rec))).backward()
        for enc in net.enc:
            self.assertTrue(torch.isfinite(enc[0].weight.grad).all())
        net.eval()
        z,q = net(xs)
        torch.testing.assert_close(q.sum(1),torch.ones(5))
        torch.testing.assert_close(z[:1],net([v[:1] for v in xs])[0],atol=1e-5,rtol=1e-5)
