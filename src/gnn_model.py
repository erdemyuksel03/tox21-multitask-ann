"""GNN mimarisi: bag ozellikli GIN (GINEConv) + global mean+max pooling.

GIN mi GCN mi? GIN secildi. Gerekce:

  Xu ve ark. (2019), GIN'in mesaj toplamayi TOPLAM (sum) ile yaptigini ve bu
  sayede Weisfeiler-Lehman grafik izomorfizm testi kadar ayirt edici oldugunu,
  GCN'in ise ortalama (mean) topladigi icin bazi farkli alt-yapilari ayirt
  EDEMEDIGINI gosterir. Ornegin bir atomun 2 komsusu mu 4 komsusu mu oldugu
  bilgisi, komsular ayni tipteyse GCN'de kaybolur.

  Toksisitede tam olarak bu tur alt-yapi kimlikleri belirleyicidir ("structural
  alert" kavrami): nitro grubu, kondanse aromatik halkalar, epoksit vb. Morgan
  parmak izi de zaten alt-yapi kimligini kodlar. Dolayisiyla GIN, yerini almaya
  calistigimiz temsille ayni bilgi turunu ogrenebilecek kapasitededir; GCN bu
  kiyasi bastan dezavantajli baslatirdi.

  Bag ozelliklerini (tek/cift/aromatik, konjugasyon) kullanabilmek icin GIN'in
  kenar ozellikli varyanti GINEConv kullanilir (Hu ve ark., 2020).

Cikis katmani MLP-B ile ayni mantiktadir: ortak govde + 12 logit, maskeli BCE.
Boylece fark eden tek sey TEMSILDIR (grafik vs parmak izi), gorev kurulumu degil.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool

from .graph_data import ATOM_DIM, BOND_DIM


class GNN(nn.Module):
    """Cok-gorevli GIN.

    n_layers x [GINEConv -> BatchNorm -> ReLU -> Dropout]
      -> global mean pooling + global max pooling (birlestirilir)
      -> (opsiyonel) standardize RDKit tanimlayicilari ile birlestirme
      -> MLP bas -> n_tasks logit
    """

    def __init__(
        self,
        hidden: int = 128,
        n_layers: int = 4,
        n_tasks: int = 12,
        dropout: float = 0.3,
        n_descriptors: int = 0,
        head_hidden: int = 256,
    ):
        super().__init__()
        self.n_descriptors = n_descriptors
        self.dropout = dropout

        # Atom ozelliklerini gizli boyuta tasi
        self.atom_encoder = nn.Linear(ATOM_DIM, hidden)
        # Her katman kendi bag kodlayicisini kullanir (GINEConv kenar boyutunu
        # dugum boyutuna esitlememizi ister)
        self.bond_encoders = nn.ModuleList(
            [nn.Linear(BOND_DIM, hidden) for _ in range(n_layers)]
        )

        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        for _ in range(n_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden)
            )
            self.convs.append(GINEConv(mlp, train_eps=True))
            self.batch_norms.append(nn.BatchNorm1d(hidden))

        # mean + max pooling -> 2 * hidden
        pooled = 2 * hidden + n_descriptors
        self.head = nn.Sequential(
            nn.Linear(pooled, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, n_tasks),
        )

    def forward(self, data) -> torch.Tensor:
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        h = self.atom_encoder(x)

        for conv, bn, bond_enc in zip(self.convs, self.batch_norms, self.bond_encoders):
            e = bond_enc(edge_attr)
            h = conv(h, edge_index, e)
            h = bn(h)
            h = torch.relu(h)
            h = nn.functional.dropout(h, p=self.dropout, training=self.training)

        hg = torch.cat([global_mean_pool(h, data.batch),
                        global_max_pool(h, data.batch)], dim=1)

        if self.n_descriptors > 0:
            hg = torch.cat([hg, data.desc.view(hg.size(0), -1)], dim=1)

        return self.head(hg)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_gnn(hidden: int = 128, n_layers: int = 4, dropout: float = 0.3,
              n_descriptors: int = 0, n_tasks: int = 12) -> GNN:
    return GNN(hidden=hidden, n_layers=n_layers, n_tasks=n_tasks,
               dropout=dropout, n_descriptors=n_descriptors)
