import sys
import os

def main():

    if len(sys.argv) < 2:
        help()
        sys.exit(1)

    command = sys.argv[1]

    adjectives = {}
    if command == "find-adjectives":
        if len(sys.argv) < 4:
            print("Usage: python trigrams.py find-adjectives <input_file> <output_file>")
            sys.exit(1)

        input_dir = sys.argv[2]
        output_dir = sys.argv[3]

        def addWordToCounter(container, word, pos):
            if word in container:
                container[word][pos] += 1
            else:
                container[word] = [0, 0, 0]
                container[word][pos] = 1

        
        lines = []
        for filename in os.listdir(input_dir):
            input_file = os.path.join(input_dir, filename)
            print(f"Processing file: {input_file}")
            counter = {}
            with open(input_file, 'r', encoding="utf-8") as rf:
                for line in rf:
                    words = line.strip().split()
                    if len(words) == 0:
                        continue
                    if len(words) == 1:
                        addWordToCounter(counter, words[0], 0)
                    if len(words) == 2:
                        addWordToCounter(counter, words[0], 1)
                        addWordToCounter(counter, words[1], 2)

            threshold = 1
            adjectives_acum = []
            for word, counts in counter.items():
                if counts[0] > threshold or counts[1] > threshold or counts[2] > threshold:
                    if (counts[1] > threshold or counts[2] > threshold) and (counts[2])/(counts[0] + counts[1] + counts[2]) > 0.5:
                        print(f"ADJ  {word}\t\t\t{counts[0]}\t{counts[1]}\t{counts[2]}")
                        if word not in adjectives_acum:
                            adjectives_acum.append(word)
            for word in adjectives_acum:
                adjectives[word] = adjectives.get(word, 0) + 1

                    #if counts[0] > 1 and counts[0]/(counts[0] + counts[1] + counts[2]) > 0.5:
                    #    print(f"NOUN {word}\t\t\t{counts[0]}\t{counts[1]}\t{counts[2]}")
            print(f"\n\n")


        for word, count in adjectives.items():
            if count >= 12:
                print(word, count)
if __name__ == "__main__":
    main()