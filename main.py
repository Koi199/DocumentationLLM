from pdfprocessingfuncs import ingest

# ============================================================
# Helper: pretty-print chunks
# ============================================================

def print_chunks(chunks, limit=15):
    print(f"\nTotal chunks: {len(chunks)}\n")
    for c in chunks[:limit]:
        print("--------------------------------------------------")
        print(f"Source: {c.get('source')}")
        print(f"URL/Page: {c.get('url', c.get('page_num'))}")
        print(f"Header: {c.get('header')}")
        print(f"Content:\n{c.get('content')[:500]}")
        print("--------------------------------------------------\n")


# ============================================================
# TEST CASES
# ============================================================

tests = [
    # PDF test
    "C:\\Users\\Lenovo\\Downloads\\DEC_910252325_20260731.pdf",

    # Sphinx documentation test (ESP-IDF)
    "https://docs.espressif.com/projects/esp-idf/en/latest/esp32/index.html",

    # Static HTML test (Teensy)
    "https://www.pjrc.com/store/teensy41.html",

    # Docusaurus test (Arduino Docs)
    "https://docs.arduino.cc/tutorials/nano-esp32/cheat-sheet/"
]

for item in tests:
    print("\n====================================================")
    print(f"INGESTING: {item}")
    print("====================================================")

    try:
        chunks = ingest(item)
        print_chunks(chunks)
    except Exception as e:
        print(f"Error while ingesting {item}: {e}")
