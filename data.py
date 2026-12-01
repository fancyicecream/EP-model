import torch

torch.set_num_threads(2)

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)

import random

random.seed(0)

import pandas as pd
import numpy as np

np.random.seed(0)

from torch_geometric.data import Data
from torch.utils.data import Dataset

from rdkit import Chem

from tqdm import tqdm

from utils import one_of_k_encoding_unk, one_of_k_encoding


def get_atom_features(atom, explicit_H=False):
    """
    Method that computes atom level features from rdkit atom object
    :param atom:
    :param explicit_H:
    :return: the node features of an atom
    """
    possible_atoms = ['C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Br']
    atom_features = one_of_k_encoding(atom.GetSymbol(), possible_atoms)  # 8
    if not explicit_H:
        atom_features += one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3])  # 4
    atom_features += one_of_k_encoding_unk(atom.GetImplicitValence(), [0, 1, 2, 3, 4])  # 5
    # atom_features += one_of_k_encoding_unk(atom.GetNumRadicalElectrons(), [0, 1])  # 2
    atom_features += one_of_k_encoding(atom.GetDegree(), [1, 2, 3, 4])  # 4
    atom_features += one_of_k_encoding_unk(atom.GetIsAromatic(), [True, False])  # 2


    return np.array(atom_features)


def get_bond_features(bond):
    """
    Method that computes bond level features from rdkit bond object
    :param bond: rdkit bond object
    :return: bond features, 1d numpy array
    """

    bond_type = bond.GetBondType()
    bond_feats = [
        bond_type == Chem.rdchem.BondType.SINGLE, bond_type == Chem.rdchem.BondType.DOUBLE,
        bond_type == Chem.rdchem.BondType.TRIPLE, bond_type == Chem.rdchem.BondType.AROMATIC,
        bond.GetIsConjugated(),
        bond.IsInRing()
    ]
    bond_feats += one_of_k_encoding_unk(str(bond.GetStereo()), ["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"])

    return np.array(bond_feats)


def get_graph_from_smiles(molecule_smiles, idx, mask_substructures=None):
    """
    Build a PyG molecular graph and mark atoms matched by a masking substructure.

    :param molecule_smiles: Input molecule SMILES.
    :param idx: Molecule index.
    :param mask_substructures: Optional SMILES defining the substructure to mask.
    :return: PyG Data with atom features, edge indices, bond features, and an atom mask.
    """
    molecule = Chem.MolFromSmiles(molecule_smiles)
    canonical_smiles = Chem.MolToSmiles(molecule, canonical=True)
    molecule = Chem.MolFromSmiles(canonical_smiles)

    # init mask list
    mask = [1] * molecule.GetNumAtoms()

    # Apply the substructure mask when a pattern is provided.
    if mask_substructures:

        # Parse the masking substructure from SMILES.
        substructure = Chem.MolFromSmiles(mask_substructures)

        # Find matching substructures in the molecule.
        matches = molecule.GetSubstructMatches(substructure)
        for match in matches:
            for atom_idx in match:
                if atom_idx < len(mask):
                    mask[atom_idx] = 0  # mask

    node_features = []
    edge_features = []
    bonds = []

    for i in range(molecule.GetNumAtoms()):
        atom_i = molecule.GetAtomWithIdx(i)
        atom_i_features = get_atom_features(atom_i)
        node_features.append(atom_i_features)

        for j in range(molecule.GetNumAtoms()):
            bond_ij = molecule.GetBondBetweenAtoms(i, j)
            if bond_ij is not None:
                bonds.append([i, j])
                bond_features_ij = get_bond_features(bond_ij)
                edge_features.append(bond_features_ij)

    atom_feats = torch.tensor(np.array(node_features), dtype=torch.float)
    edge_index = torch.tensor(bonds, dtype=torch.long).T
    edge_feats = torch.tensor(np.array(edge_features), dtype=torch.float)
    mask_tensor = torch.tensor(mask, dtype=torch.float)  # mask

    return Data(
        x=atom_feats,
        edge_index=edge_index,
        edge_attr=edge_feats,
        idx=idx,
        mask=mask_tensor,  # add mask
        # smiles=molecule_smiles  # save smiles
    )


def build_dataset(dataset, graph1, graph2, mol1, mol2, standard, target):
    processed = list()

    count = 0

    for idx in tqdm(range(len(dataset))):
        ep = dataset.loc[idx][graph1]
        ep_graph = get_graph_from_smiles(ep, idx)

        cr = dataset.loc[idx][graph2]
        cr_graph = get_graph_from_smiles(cr, idx)

        ep_mol = torch.tensor(dataset.loc[idx][mol1], dtype=torch.float)
        cr_mol = torch.tensor(dataset.loc[idx][mol2], dtype=torch.float)
        test_code = torch.tensor(dataset.loc[idx][standard],
                                 dtype=torch.float)  # Or torch.float depending on your needs
        label = torch.tensor(dataset.loc[idx][target], dtype=torch.float)

        processed.append([ep_graph, cr_graph, ep_mol, cr_mol, test_code, label])

    return processed, dataset


class Dataclass(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


if __name__ == "__main__":
    p = 'modulus'  # elongation / strength / modulus

    df = pd.read_csv(f'data/raw/data_{p}.csv', sep=",")

    processed_data, dataset = build_dataset(df, "ep", "cr", "ep_mol", "cr_mol", "standard_encode", p)
    torch.save(processed_data, f"./data/processed/ep_{p}.pt")
