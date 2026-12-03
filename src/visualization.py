import matplotlib.pyplot as plt

def plot_field(U, bounds, mask, path):
    plt.figure(figsize=(12, 8))
    image = plt.imshow(U, extent=bounds, origin="lower", cmap="magma")
    plt.contour(mask, extent=bounds, origin="lower", colors="white")
    plt.colorbar(image, label="u(x, y)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("u(x, y), line: boundary of mask")
    plt.savefig(path, dpi=300)
    plt.close()