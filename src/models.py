"""Length-aware compact hybrids and representation-matched recurrent controls."""
import math,copy
import torch
from torch import nn

class Network(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=copy.deepcopy(cfg);name=cfg['model'];length=cfg['length'];drop=cfg.get('dropout',.2);width=32
        active={'cnn':('cnn',),'transformer':('temporal',),'mlp':('mlp',),'cnn_mlp':('cnn','mlp'),
            'transformer_mlp':('temporal','mlp'),'cnn_transformer':('cnn','temporal'),'full':('cnn','temporal','mlp'),
            'cnn_spectral_gru':('cnn','temporal'),'cnn_spectral_lstm':('cnn','temporal'),
            'cnn_spectral_gru_mlp':('cnn','temporal','mlp'),'cnn_spectral_lstm_mlp':('cnn','temporal','mlp'),
            'spectral_gru_mlp':('temporal','mlp'),'spectral_lstm_mlp':('temporal','mlp'),
            'raw_time_cnn_transformer':('cnn','temporal'),'raw_time_full':('cnn','temporal','mlp'),
            'gru_mlp':('mlp',),'lstm_mlp':('mlp',)}
        self.active=active.get(name,());self.recurrent_only=name in ['gru','lstm','gru_mlp','lstm_mlp'];self.spectral=not name.startswith('raw_time_');dim=0
        if self.recurrent_only:
            self.project=nn.Linear(20,width);cls=nn.GRU if name.startswith('gru') else nn.LSTM;self.recurrent=cls(width,width,batch_first=True);dim=64
        if 'cnn' in self.active:
            parts=[];previous=4
            for j,(size,kernel) in enumerate(zip([16,32,64],[7,5,3])):
                parts.extend([nn.Conv1d(previous,size,kernel,padding=kernel//2),nn.GroupNorm(8,size),nn.GELU()])
                parts.extend([nn.MaxPool1d(2),nn.Dropout(drop)] if j<2 else [nn.AdaptiveAvgPool1d(1)]);previous=size
            self.cnn=nn.Sequential(*parts);dim+=64
        if 'temporal' in self.active:
            self.patch=nn.Conv1d(4,width,5,stride=5);tokens=min((length//2 if self.spectral else length)//5,cfg.get('token_cap',100))
            self.register_buffer('spectral_window',torch.hann_window(length,periodic=False).view(1,1,length))
            position=torch.arange(tokens).float().unsqueeze(1);frequency=torch.exp(torch.arange(0,width,2).float()*(-math.log(10000.)/width));pe=torch.zeros(tokens,width);pe[:,0::2]=torch.sin(position*frequency);pe[:,1::2]=torch.cos(position*frequency)
            self.register_buffer('position',pe.unsqueeze(0));self.position_dropout=nn.Dropout(drop)
            if 'spectral_gru' in name or 'spectral_lstm' in name:
                cls=nn.GRU if 'gru' in name else nn.LSTM;self.temporal=cls(width,width,batch_first=True)
            else:
                layer=nn.TransformerEncoderLayer(width,4,dim_feedforward=128,dropout=drop,activation='gelu',batch_first=True,norm_first=True)
                self.temporal=nn.TransformerEncoder(layer,1,enable_nested_tensor=False)
            self.temporal_norm=nn.LayerNorm(width);dim+=width
        if 'mlp' in self.active:
            self.feature_net=nn.Sequential(nn.Linear(18,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(drop),nn.Linear(64,32),nn.LayerNorm(32),nn.GELU(),nn.Dropout(drop));dim+=32
        self.head=nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(drop),nn.Linear(128,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(drop),nn.Linear(64,3))
    def forward(self,sequence,features):
        x=sequence.transpose(1,2);parts=[]
        if self.recurrent_only:
            tokens=self.project(sequence.reshape(len(sequence),self.cfg['length']//5,20));states,_=self.recurrent(tokens);parts=[states.mean(1),states[:,-1]]
        if 'cnn' in self.active:parts.append(self.cnn(x).squeeze(-1))
        if 'temporal' in self.active:
            z=x
            if self.spectral:
                z=z-z.mean(-1,keepdim=True);power=torch.fft.rfft(z*self.spectral_window,dim=-1).abs().square()[:,:,1:]
                z=torch.log1p(1e4*power/power.sum(-1,keepdim=True).clamp_min(1e-12))
            projected=self.patch(z)
            if projected.shape[-1]>self.position.shape[1]:projected=torch.nn.functional.adaptive_avg_pool1d(projected,self.position.shape[1])
            tokens=self.position_dropout(projected.transpose(1,2)+self.position)
            state=self.temporal(tokens);state=state[0] if isinstance(state,tuple) else state
            parts.append(self.temporal_norm(state).mean(1))
        if 'mlp' in self.active:parts.append(self.feature_net(features))
        return self.head(torch.cat(parts,1))

def build(cfg):return Network(cfg)
