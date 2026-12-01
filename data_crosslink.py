import torch
from pathlib import Path
from tempfile import NamedTemporaryFile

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
from crosslink import amine_crosslink, epoxy_crosslink


def _mol_from_smiles(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError(f"SMILES must be a non-empty string: {smiles!r}")
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return molecule


def get_processed_smiles(epoxy_smiles, amine_smiles):
    """Generate processed SMILES using the reference reactants in crosslink.py."""
    epoxy_product = epoxy_crosslink(
        _mol_from_smiles(epoxy_smiles), _mol_from_smiles('CNC')
    )
    amine_product = amine_crosslink(
        _mol_from_smiles('CC1CO1'), _mol_from_smiles(amine_smiles)
    )
    Chem.SanitizeMol(epoxy_product)
    Chem.SanitizeMol(amine_product)
    return (
        Chem.MolToSmiles(epoxy_product, canonical=True),
        Chem.MolToSmiles(amine_product, canonical=True),
    )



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

def get_graph_from_smile(molecule_smiles, idx, mask_substructures=None):
    """
    Build a PyG molecular graph and mark atoms matched by a SMARTS mask.
    :param molecule_smiles: Input molecule SMILES.
    :param idx: Molecule index.
    :param mask_substructures: Optional SMARTS pattern defining the atoms to mask.
    :return: PyG Data with atom features, edge indices, bond features, and an atom mask.
    """

    molecule = _mol_from_smiles(molecule_smiles)
    canonical_smiles = Chem.MolToSmiles(molecule, canonical=True)
    molecule = Chem.MolFromSmiles(canonical_smiles)

    # Initialize all atoms as unmasked (1).
    mask = [1] * molecule.GetNumAtoms()

    # Apply the substructure mask when a pattern is provided.
    if mask_substructures:

        # Parse the masking substructure from SMARTS.
        # substructure = Chem.MolFromSmiles(mask_substructures)
        substructure = Chem.MolFromSmarts(mask_substructures)

        # Find matching substructures in the molecule.
        match_bool = molecule.HasSubstructMatch(substructure)
        if match_bool:
            matches = molecule.GetSubstructMatches(substructure)

            for match in matches:
                for frag_idx, mol_idx in enumerate(match):
                    atom = substructure.GetAtomWithIdx(frag_idx)
                    if atom.GetAtomicNum() != 0:
                        mask[mol_idx] = 0  # Mark the atom as masked.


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
    mask_tensor = torch.tensor(mask, dtype=torch.float)  # Atom mask flags.

    return Data(
        x=atom_feats,
        edge_index=edge_index,
        edge_attr=edge_feats,
        idx=idx,
        mask=mask_tensor,  # Include atom mask flags.
        # smiles=molecule_smiles  # Retain SMILES for later processing.
    )

def build_dataset(dataset, graph1='ep', graph2='cr', graph3='ep_processed',
                  graph4='cr_processed', mol1='ep_mol', mol2='cr_mol',
                  standard='standard_encode', target='modulus'):
    """Build eight-field samples, generating missing processed SMILES as needed."""
    required_columns = [graph1, graph2, mol1, mol2, standard, target]
    missing_columns = [column for column in required_columns if column not in dataset.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    processed = list()
    ep_processed_values = []
    cr_processed_values = []

    for idx, (row_index, row) in enumerate(tqdm(dataset.iterrows(), total=len(dataset))):
        ep_processed = row.get(graph3, '')
        cr_processed = row.get(graph4, '')
        missing_ep = pd.isna(ep_processed) or not str(ep_processed).strip()
        missing_cr = pd.isna(cr_processed) or not str(cr_processed).strip()

        try:
            if missing_ep or missing_cr:
                generated_ep, generated_cr = get_processed_smiles(row[graph1], row[graph2])
                if missing_ep:
                    ep_processed = generated_ep
                if missing_cr:
                    cr_processed = generated_cr

            ep_graph = get_graph_from_smile(row[graph1], idx)
            cr_graph = get_graph_from_smile(row[graph2], idx)
            ep_processed_graph = get_graph_from_smile(ep_processed, idx)
            cr_processed_graph = get_graph_from_smile(cr_processed, idx)
        except (ValueError, TypeError, RuntimeError) as error:
            raise ValueError(f"Cannot build crosslink graphs for row {row_index!r}: {error}") from error

        ep_processed_values.append(ep_processed)
        cr_processed_values.append(cr_processed)
        ep_mol = torch.tensor(row[mol1], dtype=torch.float)
        cr_mol = torch.tensor(row[mol2], dtype=torch.float)
        test_code = torch.tensor(row[standard],
                                 dtype=torch.float)  # Or torch.float depending on your needs
        label = torch.tensor(row[target], dtype=torch.float)

        processed.append([ep_graph, cr_graph, ep_processed_graph, cr_processed_graph, ep_mol, cr_mol, test_code, label])

    dataset = dataset.copy()
    dataset[graph3] = ep_processed_values
    dataset[graph4] = cr_processed_values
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
    processed_data, dataset = build_dataset(df, target=p)
    output_path = Path(f'data/processed/ep_{p}_crosslink.pt')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix='.pt', delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        torch.save(processed_data, temporary_path)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f'Saved {len(processed_data)} crosslink graph samples to {output_path}')
