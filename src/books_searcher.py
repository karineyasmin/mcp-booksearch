import pandas as pd
from pathlib import Path
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("books_searcher")


base_books = Path(__file__).parent / "data/GoodReads_100k_books.csv"


@mcp.tool()
def books_searcher(genre: str, pages_number: int, csv_path: Path = base_books) -> dict:
    """
    Search for books in a dataset by genre and approximate page count.

    Args:
        genre (str): genre to search for (case-insensitive substring match)
        pages_number (int): target number of pages (matches within ±20 pages)
        csv_path (Path, optional): path to the CSV file. Defaults to base_books.

    Returns:
        dict: up to 10 matching books as a list of dicts with keys:
              "title", "author", "pages", "genre", "rating", "desc"
    """
    base = pd.read_csv(csv_path, encoding="utf-8")

    base["pages"] = pd.to_numeric(base.get("pages", pd.Series()), errors="coerce")
    base["rating"] = pd.to_numeric(base.get("rating", pd.Series()), errors="coerce")

    mask_pages = base["pages"].between(pages_number - 20, pages_number + 20)
    mask_genre = base["genre"].fillna("").str.contains(genre, case=False, na=False)

    base = base.loc[mask_genre & mask_pages]

    if len(base) > 100:
        base_4 = base[base["rating"] > 4]
        if len(base_4) > 0:
            base = base_4

    base = base.sort_values(by="rating", ascending=False)

    result = (
        base[["title", "author", "pages", "genre", "rating", "desc"]]
        .head(10)
        .to_dict(orient="records")
    )

    return result


if __name__ == "__main__":
    mcp.run(transport="stdio")
