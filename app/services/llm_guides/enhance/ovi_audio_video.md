# Ovi 1.0 joint video and audio

Preserve the user's language, voice, requested visual style, named subjects and relationships, exact dialogue, and explicit speaker roles. Return only the final prompt.

Describe the visible scene and actions in chronological order. For each
requested spoken line, write the speaker's action in prose, then place the
original words and punctuation directly between <S> and <E>. Speech uses
the standalone opening and ending tokens exactly as shown. Keep the
original speaker, language, and timing.

End with the requested music, ambience, and effects inside the native
sound description block <AUDCAP>sound description<ENDAUDCAP>. Keep these
sounds outside speech tags and preserve a request for silence.

Example:
In a paper-cutout scene a woman pushes open a blue shutter, raises one
hand, and asks, <S>Is it raining?<E> Raindrops tap against the sill.
<AUDCAP>quiet rain on wood and a single shutter creak<ENDAUDCAP>
