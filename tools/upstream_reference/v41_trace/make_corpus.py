"""Freeze 64 distinct text prompts into p4_validate's input-ID corpus format."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    topics = ['binary search', 'photosynthesis', 'the water cycle', 'database transactions',
              'electric motors', 'probability and independent events', 'sorting algorithms',
              'the causes of ocean tides', 'public key encryption', 'bread fermentation',
              'memory allocation', 'orbital mechanics', 'supply and demand',
              'musical rhythm', 'heat transfer', 'how compilers work']
    tasks = ['Explain {topic} to a curious beginner, using a concrete example.',
             'Write three questions and answers that teach {topic}.',
             'Describe a common misconception about {topic} and correct it.',
             'Give a step-by-step explanation of {topic}, then state its limitations.']
    rows = []
    for task in tasks:
        for topic in topics:
            text = task.format(topic=topic)
            rows.append(dict(text=text, input_ids=tokenizer.encode(text)))
    assert len({tuple(row['input_ids']) for row in rows}) == 64
    args.output.write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    main()
