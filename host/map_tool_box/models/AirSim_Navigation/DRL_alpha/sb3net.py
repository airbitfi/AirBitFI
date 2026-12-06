import torch

# elements should be float32 tensors cast to same device as model
# img should be normalized between 0 and 1 with shape [batch_size, 3, 144, 256]
# vec should be normalized between -1 and 1 with shape [batch_size, 12]
class SB3Net(torch.nn.Module):
    def __init__(self, cnn_extractor, linear_extractor, vec_extractor, q_net):
        super(SB3Net, self).__init__()
        self.cnn_extractor = cnn_extractor
        self.linear_extractor = linear_extractor
        self.vec_extractor = vec_extractor
        self.q_net = q_net
    
    def forward(self, img, vec):
        img = self.cnn_extractor(img)
        img = self.linear_extractor(img)
        vec = self.vec_extractor(vec)
        cat = torch.cat([img, vec], dim=1)
        pred = self.q_net(cat)
        action = int(torch.argmax(pred).detach().cpu().numpy())
        return action
