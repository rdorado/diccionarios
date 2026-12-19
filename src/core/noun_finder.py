import sys
import os

from trigrams import find_relations_by_reltag, get_tagset, find_words_from_pattern

def find_noun_phrases_from_rules(tagged_file, output_dir, rules):
    reading_flag = [False]*len(rules)
    acums = [[]]*len(rules)
    results = {}
    based_name = os.path.splitext(os.path.basename(tagged_file))[0]
    print(f"Processing tagged file: {based_name}")
    with open(tagged_file, 'r', encoding="utf-8") as tf:
        for line in tf:
            pairs = [token.split('/') for token in line.strip().split()]

            for pair in pairs:
                word = pair[0]
                tag = pair[1]

                if tag == "UNK":
                    for i in range(len(reading_flag)):
                        if reading_flag[i]:
                            acums[i].append(word)
                else:                            
                    for i, (tag1, tag2) in enumerate(rules):
                        if tag == tag2 and reading_flag[i]:
                            reading_flag[i] = False
                            if len(acums[i]) > 0:
                                print((tag1, tag2), acums[i])
                                if (tag1, tag2) in results:
                                    results[(tag1, tag2)].append(" ".join(acums[i]))
                                else:
                                    results[(tag1, tag2)] = [" ".join(acums[i])]
                        if tag == tag1:
                            #print(f"Start {tag}")
                            reading_flag[i] = True
                            acums[i] = []
                        if tag != tag1 and tag != tag2:
                            reading_flag[i] = False
                            acums[i] = []

    for (tag1, tag2), noun_phrases in results.items():
        output_file = os.path.join(output_dir, f"{based_name}_{tag1}_{tag2}.txt")
        noun_phrases = sorted(noun_phrases)
        with open(output_file, 'w', encoding="utf-8") as of:
            for np in noun_phrases:
                of.write(f"{np}\n")
        print(f"Wrote noun phrases for rule {tag1} {tag2} to file: {output_file}")

def main():

    if len(sys.argv) < 2:
        help()
        sys.exit(1)

    command = sys.argv[1]

    if command == "find-np-from-rules":
        if len(sys.argv) < 4:
            print("Usage: python trigrams.py find-np-from-rules <input_file> <output_file>")
            sys.exit(1)

        rules_file = sys.argv[2]
        tagged_file_dir = sys.argv[3]
        output_dir = sys.argv[4]

        with open(rules_file, 'r', encoding="utf-8") as rf:
            rules = [tuple(line.split()) for line in rf if line.strip() != ""]
            rules = [item for item in rules if item[0] not in ["UNK", ",", ".", ":", ";", "¡", "!", "¿", "?"] and item[1] not in ["UNK", ",", ".", ":", ";", "¡", "!", "¿", "?"]]
        
        start_tagset = {}
        end_tagset = {}
        
        '''
        for i, (tag1, tag2) in enumerate(rules):
            if tag1 not in start_tagset:
                start_tagset[tag1] = [i]
            else:
                start_tagset[tag1].append(i)
            if tag2 not in end_tagset:
                end_tagset[tag2] = [i]
            else:
                end_tagset[tag2].append(i)
        '''
        for filename in os.listdir(tagged_file_dir):
            tagged_file =  os.path.join(tagged_file_dir, filename)
            find_noun_phrases_from_rules(tagged_file, output_dir, rules)

    elif command == "find-nouns-graph":
        if len(sys.argv) < 5:
            print("Usage: python trigrams.py search-words-by-pattern <input_file> <tag1> <tag2> <tag3> threshold")
            sys.exit(1)

        rules_file = sys.argv[2]
        input_file = sys.argv[3]
        noun_bitag_file = sys.argv[4]
        noun_list_file = sys.argv[5]
        semnet_file = sys.argv[6]
        valid_correlation = float(sys.argv[7])
        word_min_occurrence = int(sys.argv[8])
        word_min_relations = int(sys.argv[9])

        if not os.path.isfile(rules_file):
            print("Error. Provided input rules file does not exist. Exiting.")
            sys.exit(1)

        if not os.path.isfile(input_file):
            print("Error. Provided input tags file does not exist. Exiting.")
            sys.exit(1)

        def check_valid_corelation(word, pairs, value):
            left = 0
            right = 0
            for (w1, w2), count in pairs:
                if word == w1: left += 1
                if word == w2: right += 1
            return min(left, right)/(left+right+1) > value

        def find_noun_candidates_by_tag(taggset, threshold):
            result = {}
            for tag in tagset:
                relations = find_relations_by_reltag(input_file, tag, threshold)
                result[tag] = relations
            return result
        #curr_id = 0
        #word_id_dict = {}
        #vectors = []
        #rules = []

        tagset = get_tagset(input_file)
        tagset = [item for item in tagset if item not in ["UNK", ",", ".", ":", ";", "¡", "!", "¿", "?"]]
        
        relations = find_noun_candidates_by_tag(tagset, threshold=3)

        collector = {}
        tag_counter = {}
        rule_count = 0

        print("Processing rules from file: ")
        with open(rules_file, 'r', encoding="utf-8") as input_f:
            for line in input_f:
                if "." in line: continue
                if "," in line: continue
                if ":" in line: continue

                rule = line.strip()
                collector[rule] = {}
                rule_count += 1

                (tag1, tag3) = line.strip().split()
                result = find_words_from_pattern(input_file, tag1, tag3)
                
                tag_collector = {}
                for tag in tagset:
                    words_in_tag = {}
                    collector[rule][tag] = {}
                    for word, count in result.items():
                        if count < word_min_occurrence: continue
                        try:
                            pairs = relations[tag][word]
                            if check_valid_corelation(word, pairs, valid_correlation) and len(pairs) > word_min_relations:
                                words_in_tag[word] = pairs
                                
                                if tag in tag_collector:
                                    tag_collector[tag].append(pairs)
                                else:
                                    tag_collector[tag] = [pairs]

                                collector[rule][tag][word] = pairs 
                        except KeyError:
                            continue

                for tag, pairs_list in tag_collector.items():
                    if len(pairs_list) >= 2:
                        tag_counter[tag] = tag_counter.get(tag, 0) + 1

                    #if len(words_in_tag) >= 2:
                        #print(f"   {tag} {len(words_in_tag)}")
                        #output_f.write(f"{tag}\n")

                            #for (w1, w2), count in pairs:
                            #    print(f"      {w1} - {w2} : {count}")

        accepted_tags = list(tag_counter.keys())

        nouns_found = []
        semnet = {}

        idcount = 1
        with open(noun_bitag_file, 'w', encoding="utf-8") as output_f:
            for rule, tagdict in collector.items():
                rule_written = False
                for tag, pairs in tagdict.items():
                    if tag in accepted_tags and len(pairs) > 0:
                        if not rule_written: 
                            output_f.write(f"N{idcount}:{rule}\n")
                            idcount += 1
                            rule_written = True
                        print(f"{rule}")
                        print(f"   {tag}")
                        for word, pair_list in pairs.items():
                            if word not in nouns_found:
                                nouns_found.append(word)
                            print(f"      {word}")
                            for (w1, w2), count in pair_list:
                                print(f"        {w1} - {w2} : {count}")
                                if w1 in semnet:
                                    if w2 not in semnet[w1]:
                                        semnet[w1].append(w2)
                                else:
                                    semnet[w1] = [w2]

        with open(noun_list_file, 'w', encoding="utf-8") as output_f:
            for noun in nouns_found:
                output_f.write(f"{noun}\n")

        with open(semnet_file, 'w', encoding="utf-8") as output_f:
            for word, related_words in semnet.items():
                output_f.write(f"{word}\n")
                for related_word in related_words:
                    output_f.write(f"  {related_word}\n")
        
        """            
            for rule, tagdict in collector.items():
                print(f"{rule}")
                output_f.write(f"{rule}\n")
                for tag, pairs in tagdict.items():
                    print(f"   {tag}")
                    output_f.write(f"   {tag}\n")
        """     

if __name__ == "__main__":
    main()