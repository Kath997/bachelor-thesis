import glob
import json
import os
from itertools import chain


def load_books_by_author(author_name):

    # načtení KČV jako trénovací data 
    with open(os.path.join(os.path.dirname(__file__),"..", "token-stylo.json")) as f:
        all_docs = json.load(f)
    
    # filtrování knih podle autora (case-insensitive)
    matching_books = [doc for doc in all_docs if author_name.lower() in doc.get('autor', '').lower()]
    
    return matching_books


def save_book_to_txt(book_data, output_dir="saved_books"):

    # vytvoření výstupního adresáře, pokud neexistuje
    output_path = os.path.join(os.path.dirname(__file__), output_dir)
    os.makedirs(output_path, exist_ok=True)
    
    # vytvoření názvu souboru na základě ID a názvu knihy
    filename = f"{book_data['bookid']}_{book_data['autor'].replace(' ', '_')}_{book_data['title'].replace(' ', '_')}.txt"
    filepath = os.path.join(output_path, filename)
    
    # spojení textu knihy do jednoho řetězce
    book_text = ' '.join(book_data['book'])
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(book_text)
    
    print(f"Saved: {filename}")
    return filepath


# Příklad použití
if __name__ == "__main__":
    author_to_search = "Vavák, František Jan" 
    
    print(f"Searching for books by author containing: '{author_to_search}'")
    books = load_books_by_author(author_to_search)
    
    if books:
        print(f"\nFound {len(books)} book(s):")
        for book in books:
            print(f"  - {book['title']} by {book['autor']} (ID: {book['bookid']})")
        
        # uložení nalezených knih do textových souborů
        print("\nSaving books to text files...")
        for book in books:
            save_book_to_txt(book)
        
        print("\nDone!")
    else:
        print(f"No books found for author: {author_to_search}")