import glob
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# Read MIDI files
notes = []

for file in glob.glob("midi_files/*.mid"):
    print("Reading:", file)

    midi = converter.parse(file)

    try:
        parts = instrument.partitionByInstrument(midi)
        notes_to_parse = parts.parts[0].recurse()
    except:
        notes_to_parse = midi.flat.notes

    for element in notes_to_parse:

        if isinstance(element, note.Note):
            notes.append(str(element.pitch))

        elif isinstance(element, chord.Chord):
            notes.append('.'.join(str(n) for n in element.normalOrder))

print("Total Notes:", len(notes))

# Create mappings
pitchnames = sorted(set(notes))

note_to_int = dict(
    (note_name, number)
    for number, note_name in enumerate(pitchnames)
)

# Prepare sequences
sequence_length = 50

network_input = []
network_output = []

for i in range(len(notes) - sequence_length):

    sequence_in = notes[i:i + sequence_length]
    sequence_out = notes[i + sequence_length]

    network_input.append(
        [note_to_int[char] for char in sequence_in]
    )

    network_output.append(
        note_to_int[sequence_out]
    )

n_patterns = len(network_input)

network_input = np.reshape(
    network_input,
    (n_patterns, sequence_length, 1)
)

network_input = network_input / float(len(pitchnames))

network_output = np.array(network_output)

print("Training Patterns:", n_patterns)

# Build Model
model = Sequential()

model.add(
    LSTM(
        128,
        input_shape=(network_input.shape[1],
                     network_input.shape[2]),
        return_sequences=True
    )
)

model.add(Dropout(0.2))

model.add(LSTM(128))

model.add(Dense(128, activation='relu'))

model.add(Dense(len(pitchnames),
                activation='softmax'))

model.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam'
)

# Train Model
print("Training Started...")

model.fit(
    network_input,
    network_output,
    epochs=10,
    batch_size=64
)

print("Training Completed")

# Generate Music
start = np.random.randint(0, len(network_input)-1)

pattern = network_input[start]

prediction_output = []

for note_index in range(100):

    prediction_input = np.reshape(
        pattern,
        (1, len(pattern), 1)
    )

    prediction = model.predict(
        prediction_input,
        verbose=0
    )

    index = np.argmax(prediction)

    result = pitchnames[index]

    prediction_output.append(result)

    pattern = np.append(
        pattern,
        index / float(len(pitchnames))
    )

    pattern = pattern[1:]

# Convert to MIDI
offset = 0
output_notes = []

for pattern in prediction_output:

    try:
        if '.' in pattern:

            notes_in_chord = pattern.split('.')

            chord_notes = []

            for current_note in notes_in_chord:

                new_note = note.Note(
                    int(current_note)
                )

                new_note.storedInstrument = instrument.Piano()

                chord_notes.append(new_note)

            new_chord = chord.Chord(chord_notes)

            new_chord.offset = offset

            output_notes.append(new_chord)

        else:

            new_note = note.Note(pattern)

            new_note.offset = offset

            new_note.storedInstrument = instrument.Piano()

            output_notes.append(new_note)

    except:

        new_note = note.Note("C4")

        new_note.offset = offset

        output_notes.append(new_note)

    offset += 0.5

midi_stream = stream.Stream(output_notes)

midi_stream.write(
    'midi',
    fp='generated_music.mid'
)

print("Music Generated Successfully!")
print("File Saved As: generated_music.mid")
