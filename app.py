"""A web page for StoryGPT: run `python app.py`, then open the address it prints."""
import gradio as gr

from generate import clean_start, how_long, load_model
from minigpt.writing import default_words, fewest_words, into_paragraphs, load_names, most_words, tell_story
from minigpt.writing import temperature as default_temperature

model = load_model()  # loaded once, then shared by every visitor
names = load_names()


def write(start, words, temperature):
    start = clean_start(start)
    if not start:
        return "Type the first few words of a story, for example: *lily found a magic door*"
    story = tell_story(model, start, int(words), temperature)
    paragraphs = into_paragraphs(story, names).split("\n\n")
    text = "\n\n".join(p.replace("\n", " ") for p in paragraphs)  # undo the 80-character lines
    return text + "\n\n*" + how_long(story, int(words)) + "*"


with gr.Blocks(title="StoryGPT") as page:
    gr.Markdown(
        "# StoryGPT\n"
        "A small GPT (4.9 million weights) built from scratch and trained on children's stories. "
        "Type how a story starts and it writes the rest, one piece at a time. "
        "It writes in simple English and often loses the plot: it's tiny."
    )
    start = gr.Textbox(label="How does it start?", placeholder="lily found a magic door")
    words = gr.Slider(fewest_words, most_words, value=default_words, step=10, label="Length (words)")
    with gr.Accordion("More settings", open=False):
        temperature = gr.Slider(
            0.3, 1.5, value=default_temperature, step=0.1, label="Creativity (temperature)",
            info="Low: safe and repetitive. High: surprising, then nonsense.",
        )
    button = gr.Button("Write story", variant="primary")
    story = gr.Markdown()
    gr.Examples(
        [["lily found a magic door"], ["one day, a little robot wanted to fly"],
         ["max and sam went to the beach"], ["the dragon was scared of the dark"]],
        inputs=start,
    )
    gr.on([button.click, start.submit], write, [start, words, temperature], story, api_name="write")

if __name__ == "__main__":
    page.launch()
