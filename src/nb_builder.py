"""Small helper for assembling .ipynb files from lists of (type, source) cells."""
import nbformat as nbf


def build_notebook(cells, out_path):
    nb = nbf.v4.new_notebook()
    nb_cells = []
    for cell_type, source in cells:
        if cell_type == "markdown":
            nb_cells.append(nbf.v4.new_markdown_cell(source))
        elif cell_type == "code":
            nb_cells.append(nbf.v4.new_code_cell(source))
        else:
            raise ValueError(f"Unknown cell type: {cell_type}")
    nb["cells"] = nb_cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    }
    with open(out_path, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote {out_path} with {len(nb_cells)} cells")
