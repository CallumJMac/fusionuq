import click


@click.group()
def cli():
    """FusionUQ — Uncertainty Quantification for ML interatomic potentials."""


@cli.command()
@click.option("--structure", default="W_bcc", type=click.Choice(["W_bcc"]), help="Structure to evaluate")
@click.option("--heads", default="omat_pbe,mptraj", help="Comma-separated MACE-MH-1 heads to use")
def predict(structure, heads):
    """Run MHC ensemble prediction on a structure."""
    import warnings
    from ase.build import bulk
    from fusionuq.models.mhc_ensemble import MHCEnsemble

    head_list = [h.strip() for h in heads.split(",")]
    atoms = bulk("W", "bcc", a=3.165, cubic=True) * (2, 2, 2)

    click.echo(f"Running MHC ensemble ({len(head_list)} heads) on {structure} ({len(atoms)} atoms)...")
    click.echo("Note: first run downloads MACE model weights (~500MB)...")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ensemble = MHCEnsemble(heads=head_list)
        result = ensemble.predict(atoms)
        for warning in w:
            if issubclass(warning.category, RuntimeWarning):
                click.echo(f"Warning: {warning.message}")

    click.echo(f"\n{result.summary()}")
    click.echo(f"Forces std (mean over atoms): {result.forces_std.mean():.4f} eV/Å")


@cli.command()
def benchmark():
    """Run calibration benchmark on pure W structures (uses mocked data if model unavailable)."""
    import warnings
    from ase.build import bulk
    import numpy as np
    from fusionuq.models.mhc_ensemble import MHCEnsemble
    from fusionuq.benchmark import run_benchmark

    click.echo("Building W test set (5 structures with volume perturbations)...")
    base = bulk("W", "bcc", a=3.165, cubic=True) * (2, 2, 2)
    structures = []
    for scale in [0.98, 0.99, 1.0, 1.01, 1.02]:
        s = base.copy()
        s.set_cell(s.cell * scale, scale_atoms=True)
        structures.append(s)

    ensemble = MHCEnsemble(heads=["omat_pbe", "mptraj"])
    click.echo("Running ensemble predictions (downloads model on first run)...")
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        ref_ensemble = MHCEnsemble(heads=["omat_pbe"])
        true_energies = [ref_ensemble.predict(s).energy_mean for s in structures]
        metrics = run_benchmark(ensemble, structures, true_energies)

    click.echo("\nBenchmark Results:")
    for k, v in metrics.items():
        if isinstance(v, float):
            click.echo(f"  {k:<35} {v:.4f}")
        else:
            click.echo(f"  {k:<35} {v}")


def main():
    cli()
