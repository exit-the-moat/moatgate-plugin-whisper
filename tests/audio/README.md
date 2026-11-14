# Test audio

`fox.wav` (5.8 s, 16 kHz mono) is synthesized, not recorded: ffmpeg's `flite` source with the `slt` voice:

    ffmpeg -f lavfi -i "flite=text='The quick brown fox jumps over the lazy dog. Moatgate turns speech into text on the CPU.':voice=slt" -ar 16000 -ac 1 fox.wav

No recording of a real person is used. The longer benchmark clip is generated the same way from `bench/gettysburg.txt`
(the Gettysburg Address, public domain) by `bench/rtf_via_moatgate.py`.
