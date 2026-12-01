import pandas as pd

from rdkit import Chem
from rdkit.Chem import AllChem

def sanitize_mol(mol):
    """Attempt molecule sanitization and refresh valence properties."""
    try:
        # Try standard molecule sanitization first.
        Chem.SanitizeMol(mol)
        return mol
    except:
        try:
            # If sanitization fails, remove explicit hydrogens and retry.
            mol = Chem.RemoveHs(mol)
            Chem.SanitizeMol(mol)
            return mol
        except:
            # Refresh atomic property caches as a final fallback.
            for atom in mol.GetAtoms():
                atom.UpdatePropertyCache()
            return mol


def epoxy_crosslink(epoxy_mol, amine_mol, max_iters=10):
    """
    Iteratively react the epoxy molecule with the supplied amine reactant.
    Parameters:
        epoxy_mol: Molecule containing epoxy groups.
        amine_mol: Molecule containing amine groups.
        max_iters: Maximum number of reaction iterations.
    Returns:
        The updated epoxy molecule.
    """
    # Define the reaction template.
    template = "[C:1][CH:2]1[O:3][C:4]1.[N:5]>>[C:1][CH:2]([O:3])[C:4][N:5]"
    crosslink = AllChem.ReactionFromSmarts(template)

    # Sanitize the input molecules.
    epoxy_mol = sanitize_mol(epoxy_mol)
    amine_mol = sanitize_mol(amine_mol)

    # Set the initial reactant.
    current_mol = epoxy_mol

    # Apply the reaction iteratively.
    for i in range(max_iters):
        # print(f"Iteration {i + 1}/{max_iters}")

        # Attempt the reaction.
        try:
            products = crosslink.RunReactants((current_mol, amine_mol))
        except Exception as e:
            print(f"反应失败: {str(e)}")
            break

        # print(f"Found {len(products)} possible products")

        # Stop when no reaction products are generated.
        if not products:
            # print("No reaction occurred, stopping iteration")
            break

        # Select and sanitize the first product.
        product_mol = products[0][0]
        current_mol = sanitize_mol(product_mol)

        # Inspect the current product SMILES.
        try:
            smiles = Chem.MolToSmiles(current_mol)
            # print(f"Current product SMILES: {smiles}")
        except:
            print("无法生成SMILES，但分子对象有效")

    return current_mol


def amine_crosslink(epoxy_mol, amine_mol, max_iters=10):
    """
    Iteratively react the amine molecule with the supplied epoxy reactant.
    Parameters:
        epoxy_mol: Molecule containing epoxy groups.
        amine_mol: Molecule containing amine groups.
        max_iters: Maximum number of reaction iterations.
    Returns:
        The updated amine molecule.
    """
    # Define the reaction template.
    # template = "[C:1][CH:2]1[O:3][C:4]1.[N;!H0:5]>>[C:1][CH:2]([O:3])[C:4][N:5]"
    template = "[C:1][CH:2]1[O:3][C:4]1.[N;!H0;!$(NC=O):5]>>[C:1][CH:2]([O:3])[C:4][N:5]"

    crosslink = AllChem.ReactionFromSmarts(template)

    # Sanitize the input molecules before applying the reaction.
    epoxy_mol = sanitize_mol(epoxy_mol)
    amine_mol = sanitize_mol(amine_mol)

    # Set the initial reactant.
    current_mol = amine_mol

    # Apply the reaction iteratively.
    for i in range(max_iters):
        # print(f"Iteration {i + 1}/{max_iters}")

        # Attempt the reaction.
        try:
            products = crosslink.RunReactants((epoxy_mol, current_mol))
        except Exception as e:
            print(f"反应失败: {str(e)}")
            break

        # print(f"Found {len(products)} possible products")

        # Stop when no reaction products are generated.
        if not products:
            # print("No reaction occurred, stopping iteration")
            break

        # Select and sanitize the first product.
        product_mol = products[0][0]
        current_mol = sanitize_mol(product_mol)

        # Inspect the current product SMILES.
        try:
            smiles = Chem.MolToSmiles(current_mol)
            # print(f"Current product SMILES: {smiles}")
        except:
            print("无法生成SMILES，但分子对象有效")

    return current_mol

if __name__ == '__main__':


    data = pd.read_csv('data/raw/data_modulus.csv')
    data_ep = data['ep']
    data_amine = data['cr']

    ep_processed_list = []
    amine_processed_list = []

    for ep in data_ep:
        ep_mol = Chem.MolFromSmiles(ep)
        amine_mol = Chem.MolFromSmiles('CNC')

        product = epoxy_crosslink(ep_mol, amine_mol)
        ep_processed_list.append(Chem.MolToSmiles(product))

    for amine in data_amine:
        ep_mol = Chem.MolFromSmiles('CC1CO1')
        amine_mol = Chem.MolFromSmiles(amine)

        product = amine_crosslink(ep_mol, amine_mol)
        amine_processed_list.append(Chem.MolToSmiles(product))

    data_df = pd.DataFrame(
        {
            'ep_processed': ep_processed_list,
            'cr_processed': amine_processed_list
        }
    ).to_csv('EP_processed.csv', index=False)

