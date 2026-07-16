import os

from dotenv import load_dotenv

load_dotenv()


def main():
    print(os.getenv("ANTHROPIC_API_KEY"))


if __name__ == "__main__":
    main()
