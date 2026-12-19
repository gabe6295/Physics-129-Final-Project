import argparse
import numpy as np
import awkward as ak
import uproot


# ------------------------------------------------------------
# Helper function: find a likely jet branch
# ------------------------------------------------------------
def find_jet_branch(branch_names, quantity):
    """
    Try to identify the branch containing a requested jet quantity.

    quantity should be one of:
        "pt", "eta", "phi"
    """

    # Common exact branch-name possibilities
    exact_candidates = {
        "pt": [
            "jet_pt",
            "jets_pt",
            "Jet_pt",
            "Jet.PT",
            "Jet.Pt",
        ],
        "eta": [
            "jet_eta",
            "jets_eta",
            "Jet_eta",
            "Jet.Eta",
        ],
        "phi": [
            "jet_phi",
            "jets_phi",
            "Jet_phi",
            "Jet.Phi",
        ],
    }

    # First try exact matches
    for candidate in exact_candidates[quantity]:
        if candidate in branch_names:
            return candidate

    # If that fails, search more generally
    possible = []

    for name in branch_names:
        lower = name.lower()

        # Require the branch name to look jet-related
        if "jet" not in lower:
            continue

        if quantity == "pt":
            if (
                lower.endswith("_pt")
                or lower.endswith(".pt")
                or lower.endswith("/pt")
            ):
                possible.append(name)

        elif quantity == "eta":
            if (
                lower.endswith("_eta")
                or lower.endswith(".eta")
                or lower.endswith("/eta")
            ):
                possible.append(name)

        elif quantity == "phi":
            if (
                lower.endswith("_phi")
                or lower.endswith(".phi")
                or lower.endswith("/phi")
            ):
                possible.append(name)

    if len(possible) == 1:
        return possible[0]

    if len(possible) == 0:
        raise RuntimeError(
            f"Could not automatically identify the jet {quantity} branch."
        )

    raise RuntimeError(
        f"Multiple possible jet {quantity} branches were found: {possible}"
    )


# ------------------------------------------------------------
# Helper function: identify a suitable TTree
# ------------------------------------------------------------
def find_tree(root_file):
    """
    Find a TTree that contains recognizable jet pt, eta, and phi branches.
    """

    tree_names = []

    for key, classname in root_file.classnames().items():
        if classname.startswith("TTree"):
            # Remove ROOT cycle number, e.g. ";1"
            clean_name = key.split(";")[0]
            tree_names.append(clean_name)

    if len(tree_names) == 0:
        raise RuntimeError("No TTree was found in the ROOT file.")

    print("\nTTrees found in the ROOT file:")
    for name in tree_names:
        print(f"  {name}")

    # Try each TTree until one contains recognizable jet branches
    for name in tree_names:
        tree = root_file[name]
        branches = list(tree.keys())

        try:
            pt_branch = find_jet_branch(branches, "pt")
            eta_branch = find_jet_branch(branches, "eta")
            phi_branch = find_jet_branch(branches, "phi")

            return name, pt_branch, eta_branch, phi_branch

        except RuntimeError:
            continue

    raise RuntimeError(
        "A TTree was found, but the script could not automatically "
        "identify jet pt, eta, and phi branches."
    )


# ------------------------------------------------------------
# Main analysis
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Inspect ttbar ROOT data and flatten the first six jets."
    )

    parser.add_argument(
        "input_file",
        nargs="?",
        default="ttbar_10k.root",
        help="Input ROOT file (default: ttbar_10k.root)",
    )

    parser.add_argument(
        "-o",
        "--output",
        default="ttbar_jets_flat.npy",
        help="Output NumPy file (default: ttbar_jets_flat.npy)",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # 1. Open ROOT file
    # --------------------------------------------------------
    print(f"\nOpening ROOT file: {args.input_file}")

    root_file = uproot.open(args.input_file)

    print("\nObjects stored in the ROOT file:")
    for key, classname in root_file.classnames().items():
        print(f"  {key:40s} {classname}")

    # --------------------------------------------------------
    # 2. Find the relevant TTree and jet branches
    # --------------------------------------------------------
    tree_name, pt_branch, eta_branch, phi_branch = find_tree(root_file)

    tree = root_file[tree_name]

    print("\nSelected TTree:")
    print(f"  {tree_name}")

    print(f"\nNumber of entries/events: {tree.num_entries}")

    # --------------------------------------------------------
    # 3. Print all branch names and types
    # --------------------------------------------------------
    print("\nBranches in the selected TTree:")

    for branch_name in tree.keys():
        branch = tree[branch_name]

        try:
            typename = branch.typename
        except Exception:
            typename = "unknown"

        print(f"  {branch_name:40s} {typename}")

    print("\nJet branches selected:")
    print(f"  pT  : {pt_branch}")
    print(f"  eta : {eta_branch}")
    print(f"  phi : {phi_branch}")

    # --------------------------------------------------------
    # 4. Read jet branches as Awkward Arrays
    # --------------------------------------------------------
    arrays = tree.arrays(
        [pt_branch, eta_branch, phi_branch],
        library="ak",
    )

    jet_pt = arrays[pt_branch]
    jet_eta = arrays[eta_branch]
    jet_phi = arrays[phi_branch]

    # Number of jets in each event
    n_jets = ak.num(jet_pt, axis=1)

    print("\nJet multiplicity:")
    print(f"  Minimum jets/event : {ak.min(n_jets)}")
    print(f"  Maximum jets/event : {ak.max(n_jets)}")
    print(f"  Mean jets/event    : {float(ak.mean(n_jets)):.3f}")

    # --------------------------------------------------------
    # 5. Sort jets by descending transverse momentum
    # --------------------------------------------------------
    sort_indices = ak.argsort(
        jet_pt,
        axis=1,
        ascending=False,
    )

    jet_pt = jet_pt[sort_indices]
    jet_eta = jet_eta[sort_indices]
    jet_phi = jet_phi[sort_indices]

    # Keep only the six highest-pT jets
    jet_pt = jet_pt[:, :6]
    jet_eta = jet_eta[:, :6]
    jet_phi = jet_phi[:, :6]

    # --------------------------------------------------------
    # 6. Pad events containing fewer than six jets
    # --------------------------------------------------------
    # Padding convention:
    # nonexistent jets are represented by pt = eta = phi = 0.
    jet_pt = ak.pad_none(jet_pt, 6, axis=1, clip=True)
    jet_eta = ak.pad_none(jet_eta, 6, axis=1, clip=True)
    jet_phi = ak.pad_none(jet_phi, 6, axis=1, clip=True)

    jet_pt = ak.fill_none(jet_pt, 0.0)
    jet_eta = ak.fill_none(jet_eta, 0.0)
    jet_phi = ak.fill_none(jet_phi, 0.0)

    # Convert from Awkward Arrays to ordinary NumPy arrays
    pt_np = ak.to_numpy(jet_pt)
    eta_np = ak.to_numpy(jet_eta)
    phi_np = ak.to_numpy(jet_phi)

    # --------------------------------------------------------
    # 7. Construct the flat NumPy array
    # --------------------------------------------------------
    #
    # For each event:
    #
    # jet1_pt, jet1_eta, jet1_phi,
    # jet2_pt, jet2_eta, jet2_phi,
    # ...
    # jet6_pt, jet6_eta, jet6_phi
    #
    # np.stack produces shape:
    #     (N_events, 6, 3)
    #
    # reshape converts this to:
    #     (N_events, 18)
    #
    jets_3d = np.stack(
        (pt_np, eta_np, phi_np),
        axis=2,
    )

    flat_array = jets_3d.reshape(len(pt_np), 18)

    # --------------------------------------------------------
    # 8. Save the result
    # --------------------------------------------------------
    np.save(args.output, flat_array)

    # Column names, for reference
    column_names = []

    for i in range(1, 7):
        column_names.extend(
            [
                f"jet{i}_pt",
                f"jet{i}_eta",
                f"jet{i}_phi",
            ]
        )

    print("\nColumn ordering:")
    for i, name in enumerate(column_names):
        print(f"  Column {i:2d}: {name}")

    print("\nFinal NumPy array:")
    print(f"  Shape : {flat_array.shape}")
    print(f"  dtype : {flat_array.dtype}")

    print("\nFirst three rows:")
    print(flat_array[:3])

    print(f"\nSaved flattened array to: {args.output}")

    print("\nConventions used:")
    print("  * Jets are ordered by descending pT.")
    print("  * At most six jets are retained per event.")
    print("  * Events with fewer than six jets are padded with zeros.")
    print("  * Each row contains 18 values: 6 jets x (pt, eta, phi).")

    print(
        "\nNOTE: ROOT branch names do not necessarily encode physical units. "
        "Check the dataset documentation or branch definitions before "
        "stating the pT units in your written report."
    )


if __name__ == "__main__":
    main()