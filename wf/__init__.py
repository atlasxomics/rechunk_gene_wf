from pathlib import Path

from latch.resources.workflow import workflow
from latch.resources.tasks import large_task
from latch.types.file import LatchFile
from latch.types.directory import LatchOutputDir
from latch.types.metadata import LatchMetadata, LatchParameter, LatchAuthor


@large_task
def rechunk_gene_task(
    input_h5ad: LatchFile,
    output_directory: LatchOutputDir,
    gene_block: int = 1,
    stream_block: int = 512,
) -> LatchFile:
    """Stream-copy a dense X into gene-aligned chunks (n_cells, gene_block).

    Peak RAM is ~ n_cells * stream_block * itemsize (one block at a time),
    so the task scales to very large objects on modest compute. All non-X
    AnnData fields are copied verbatim and the cells x genes orientation is
    preserved, so the output is a drop-in replacement.
    """
    import h5py
    import numpy as np  # noqa: F401  (available in the task image)

    local_in = Path(input_h5ad.local_path)
    out_name = f"{local_in.stem}_gene_chunked.h5ad"
    local_out = Path("/root") / out_name

    with h5py.File(local_in, "r") as src, h5py.File(local_out, "w") as dst:
        for k, v in src.attrs.items():          # root encoding attrs
            dst.attrs[k] = v
        for key in src.keys():                  # copy everything except X verbatim
            if key != "X":
                src.copy(key, dst)

        xsrc = src["X"]
        if isinstance(xsrc, h5py.Group):
            raise ValueError(
                "X is stored sparse (an HDF5 group); this workflow rechunks dense X only."
            )

        n_obs, n_var = xsrc.shape
        x_attrs = dict(xsrc.attrs)
        dset = dst.create_dataset(
            "X",
            shape=(n_obs, n_var),
            dtype=xsrc.dtype,
            chunks=(n_obs, gene_block),          # per-gene chunk, no compression
        )
        for start in range(0, n_var, stream_block):
            stop = min(start + stream_block, n_var)
            dset[:, start:stop] = xsrc[:, start:stop]
        for k, v in x_attrs.items():
            dset.attrs[k] = v

    remote_dir = output_directory.remote_path.rstrip("/")
    return LatchFile(str(local_out), f"{remote_dir}/{out_name}")


metadata = LatchMetadata(
    display_name="Gene-chunk h5ad for fast backed reads",
    author=LatchAuthor(name="Latch Plots"),
    parameters={
        "input_h5ad": LatchParameter(
            display_name="Input .h5ad (dense X)",
            description="AnnData .h5ad with a dense X to re-chunk for fast per-gene backed reads.",
        ),
        "output_directory": LatchParameter(
            display_name="Output directory",
            description="Latch Data directory where the gene-chunked .h5ad is written.",
        ),
        "gene_block": LatchParameter(
            display_name="Genes per chunk",
            description="HDF5 chunk width in genes. 1 = fastest single-gene reads.",
        ),
        "stream_block": LatchParameter(
            display_name="Streaming block (genes)",
            description="Genes copied per iteration; controls peak RAM (n_cells x stream_block).",
        ),
    },
)


@workflow(metadata)
def gene_chunk_h5ad(
    input_h5ad: LatchFile,
    output_directory: LatchOutputDir,
    gene_block: int = 1,
    stream_block: int = 512,
) -> LatchFile:
    """Re-chunk a dense .h5ad's X for fast backed per-gene reads.

    Streams X into chunk shape (n_cells, gene_block), uncompressed, keeping
    the standard cells x genes orientation and all other AnnData fields.
    Turns multi-second backed color-by reads into ~milliseconds with no
    viewer/format change.
    """
    return rechunk_gene_task(
        input_h5ad=input_h5ad,
        output_directory=output_directory,
        gene_block=gene_block,
        stream_block=stream_block,
    )
