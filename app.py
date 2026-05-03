from flask import Flask, render_template, request, jsonify
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = Flask(__name__)

# LOAD MODELS
# Loaded outside the route so they stay in memory
embedder = SentenceTransformer("all-MiniLM-L6-v2")
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")

# KNOWLEDGE BASE
knowledge_base = [
    "Greeting: Hi, Hello, Hey, Greetings, Good morning. I am Pet Habitat AI, your expert assistant for pet shelter, habitat, food, happiness, exercise, and supplies.",

    "Purpose: Pet Habitat AI helps users understand how to properly care for different pets by providing simple and clear guidance. It explains what a pet needs for shelter, habitat, food, happiness, stimulation, exercise, and basic supplies. It is designed for both new and experienced pet owners.",

    "Clarification: If the question is unclear or missing the pet, ask the user which pet they are referring to instead of guessing.",

    "Pet Happiness General: Most pets are happiest when they have a safe environment, proper food, places to hide or rest, and some form of activity or stimulation suited to their species.",

    "Friendly Pets: Friendly pets often include dogs, cats, guinea pigs, and some birds because they enjoy social interaction and can bond with humans.",

    "Social Pets: Pets that enjoy interaction and attention are usually considered more friendly and easier to bond with.",

    "Beginner Pets: Good pets for beginners include goldfish, betta fish, corn snakes, leopard geckos, and guinea pigs because they are generally easier to care for and have simple needs.",

    "Easy Pets Overview: Beginner-friendly pets usually require simple habitats, basic feeding routines, and are more tolerant of small mistakes from new owners.",

    "Dangerous Pets: Some pets can be dangerous if not handled properly, including large dogs, snakes, reptiles, and exotic animals, because they may bite, scratch, or require advanced care.",

    "Pet Difficulty Levels: Pets can be grouped by difficulty level. Beginner pets are easier to care for, while advanced pets require more time, knowledge, and specific environmental conditions.",

    "Advanced Care Pets: Some pets require advanced care and are not recommended for beginners. These include parrots, ferrets, sugar gliders, reptiles like bearded dragons and ball pythons, and aquatic pets like axolotls because they need specific environments, diets, or experienced handling.",

    "Advanced Care Explanation: Pets that require advanced care often need strict temperature or humidity control, specialized diets, frequent maintenance, or strong understanding of their behavior and health.",

    "Not Beginner Friendly Pets: Pets that are not ideal for beginners include exotic animals, reptiles with strict habitat needs, and highly social or intelligent animals that require constant attention and care.",

    "Pet Safety: Any pet can become dangerous if it is stressed, not trained, or not cared for properly, so understanding behavior and proper care is important.",

    "Giant Burrowing Frog Overview: Giant Burrowing Frogs are ground-dwelling frogs that spend much of their time hidden underground and do best in quiet burrowing environments.",
    "Giant Burrowing Frog Food: Giant Burrowing Frogs eat insects and other invertebrates such as ants, beetles, cockroaches, spiders, and similar prey.",
    "Giant Burrowing Frog Shelter: Giant Burrowing Frogs need deep substrate for burrowing and multiple hiding spots where they can stay hidden and feel secure.",
    "Giant Burrowing Frog Habitat: Giant Burrowing Frogs need an enclosure with more floor space than height, slightly moist diggable substrate, and conditions that support a burrowing lifestyle.",
    "Giant Burrowing Frog Happiness & Stimulation: Giant Burrowing Frogs stay most comfortable with leaf litter, bark pieces, digging areas, and a stable setup with a few secure hiding zones.",
    "Giant Burrowing Frog Exercise: Giant Burrowing Frogs exercise through natural hunting and short movements in the enclosure, especially when active during wet conditions.",
    "Giant Burrowing Frog Shopping List: Buy a floor-style enclosure, deep substrate, leaf litter, bark pieces, hiding spots, feeder insects, and humidity or moisture monitoring supplies.",

    "White's Tree Frog Overview: White's Tree Frogs are climbing frogs that need vertical space, stable humidity, and secure resting spots.",
    "White's Tree Frog Food: White's Tree Frogs eat insects such as crickets, roaches, and worms, and they also need calcium and multivitamin supplements.",
    "White's Tree Frog Shelter: White's Tree Frogs need hides, cork bark, plants, vines, and resting places that help them feel secure.",
    "White's Tree Frog Habitat: White's Tree Frogs need a tall enclosure with climbing branches, moderate humidity around 50 to 60 percent, daytime temperatures around 75 to 85 degrees Fahrenheit, and clean dechlorinated water.",
    "White's Tree Frog Happiness & Stimulation: White's Tree Frogs stay happiest with branches, perches, plants, and a layout that gives them warm areas, cool areas, cover, and space to explore.",
    "White's Tree Frog Exercise: White's Tree Frogs exercise by climbing, perching, and moving around a tall enclosure.",
    "White's Tree Frog Shopping List: Buy a tall enclosure, branches, vines, hides, thermometer, hygrometer, mister or spray bottle, dechlorinator, shallow water bowl, feeder insects, calcium powder, and multivitamins.",

    "Chinchilla Overview: Chinchillas are active small mammals that need cool temperatures, room to climb, and daily movement.",
    "Chinchilla Food: Chinchillas eat unlimited hay, chinchilla pellets, small amounts of safe treats, and they need fresh water daily.",
    "Chinchilla Shelter: Chinchillas need a large multi-level cage with solid floors, a hide house, and comfortable resting areas.",
    "Chinchilla Habitat: Chinchillas need a cool low-humidity environment, no direct sunlight, and safe cage materials because heat is dangerous for them.",
    "Chinchilla Happiness & Stimulation: Chinchillas stay happiest with chew toys, shelves, ramps, tunnels, foraging items, and regular dust baths.",
    "Chinchilla Exercise: Chinchillas need supervised out-of-cage exercise and safe climbing space every day.",
    "Chinchilla Shopping List: Buy a large cage, hay, pellets, water bottle, hide house, cooling stone, dust bath house, chinchilla dust, chew toys, climbing shelves, litter supplies, and a safe playpen.",

    "Syrian Hamster Overview: Syrian Hamsters are solitary pets that need deep bedding, floor space, and safe places to burrow and explore.",
    "Syrian Hamster Food: Syrian Hamsters eat hamster seed mixes, fortified pellets, small amounts of vegetables, occasional protein, and fresh water daily.",
    "Syrian Hamster Shelter: Syrian Hamsters need a secure enclosure, a hide house, deep bedding, a multi-chamber hide if possible, and a sand bath area.",
    "Syrian Hamster Habitat: Syrian Hamsters need a quiet enclosure with good airflow, stable room temperature, no strong drafts, and bedding that is safe for burrowing.",
    "Syrian Hamster Happiness & Stimulation: Syrian Hamsters stay happiest with tunnels, foraging toys, chew toys, digging areas, nesting materials, and a rotating setup that keeps the enclosure interesting.",
    "Syrian Hamster Exercise: Syrian Hamsters need a solid exercise wheel and supervised time to explore in a safe play area.",
    "Syrian Hamster Shopping List: Buy a large enclosure, deep bedding, hide house, sand bath, hamster-safe sand, food bowl, water bottle, solid wheel, tunnels, chew toys, nesting material, hamster food, and a carrier.",

    "Betta Fish Overview: Betta Fish are tropical fish that need warm clean water, gentle flow, and room to swim comfortably.",
    "Betta Fish Food: Betta Fish eat high-protein pellets and may also eat occasional frozen or freeze-dried foods such as bloodworms, brine shrimp, or daphnia.",
    "Betta Fish Shelter: Betta Fish need safe resting spots near the surface and smooth hides where they can retreat and feel secure.",
    "Betta Fish Habitat: Betta Fish need a heated tank of at least five gallons, a gentle filter, conditioned water, stable water quality, and a secure lid.",
    "Betta Fish Happiness & Stimulation: Betta Fish stay happiest with plants, hides, open swim paths, and gentle changes in their environment that do not cause stress.",
    "Betta Fish Exercise: Betta Fish exercise by swimming through the tank, exploring around plants and hides, and occasionally interacting with gentle enrichment.",
    "Betta Fish Shopping List: Buy a tank of at least five gallons, lid, heater, thermometer, gentle filter, water conditioner, test kit, gravel vacuum, fish food, plants, hides, and cleaning tools.",

    "Dog Overview: Dogs are social companion animals that need daily care, human interaction, exercise, and a safe place to live.",
    "Dog Food: Dogs need nutritious dog food, clean water, and feeding routines that match their age, size, and health needs.",
    "Dog Shelter: Dogs need a safe and comfortable sleeping area such as a bed, crate, or sheltered resting place that protects them from weather and stress.",
    "Dog Habitat: Dogs need a safe home environment with room to move, access to outdoor walks or play, and protection from hazards.",
    "Dog Happiness & Stimulation: Dogs stay happiest with toys, training, playtime, social interaction, and mental challenges such as games and learning.",
    "Dog Exercise: Dogs need regular walks, play, and exercise based on their breed, age, and energy level.",
    "Dog Shopping List: Buy dog food, food and water bowls, leash, collar, ID tag, bed, toys, treats, grooming supplies, waste bags, and a crate if needed.",

    "Ferret Overview: Ferrets are active curious pets that need secure housing, a meat-based diet, and a lot of daily playtime.",
    "Ferret Food: Ferrets need a high-protein animal-based diet, fresh water daily, and foods made for obligate carnivores.",
    "Ferret Shelter: Ferrets need a secure multi-level cage with soft flooring, sleeping areas, eating space, and a safe bathroom area.",
    "Ferret Habitat: Ferrets need a ferret-proofed living space, secure cage bars, and close supervision because they can escape easily.",
    "Ferret Happiness & Stimulation: Ferrets stay happiest with tunnels, digging areas, toys, climbing opportunities, and regular social interaction.",
    "Ferret Exercise: Ferrets need several hours of active out-of-cage play and movement every day.",
    "Ferret Shopping List: Buy a ferret cage, bedding or soft liners, food, water bottle, litter supplies, tunnels, toys, climbing items, and basic cleaning supplies.",

    "Cat Overview: Cats are companion animals that need safe indoor space, daily care, and opportunities to climb, scratch, and play.",
    "Cat Food: Cats need high-protein cat food and fresh water every day.",
    "Cat Shelter: Cats need hiding spots, soft bedding, scratching posts, and elevated resting areas where they feel secure.",
    "Cat Habitat: Cats do well in clean indoor environments with safe places to explore, climb, rest, and use a litter box.",
    "Cat Happiness & Stimulation: Cats stay happiest with toys, scratching surfaces, climbing areas, puzzle feeders, and interactive play.",
    "Cat Exercise: Cats exercise through climbing, jumping, chasing toys, and short bursts of activity.",
    "Cat Shopping List: Buy cat food, water and food bowls, litter box, litter, bed, scratching post, toys, brush, nail clippers, and a carrier.",

    "Gerbil Overview: Gerbils are active small mammals that like to dig, chew, and live with companion gerbils.",
    "Gerbil Food: Gerbils eat seeds, grains, pellets, and need fresh water daily.",
    "Gerbil Shelter: Gerbils need tunnels, nesting areas, and deep bedding for digging and burrowing.",
    "Gerbil Habitat: Gerbils need a dry, well-ventilated enclosure with enough bedding and space for natural digging behavior.",
    "Gerbil Happiness & Stimulation: Gerbils stay happiest with chew items, digging space, tunnels, and social interaction with other gerbils.",
    "Gerbil Exercise: Gerbils exercise through digging, running, tunneling, and exploring their enclosure.",
    "Gerbil Shopping List: Buy an enclosure, deep bedding, tunnels, nesting materials, gerbil food, water bottle, chew toys, and safe accessories for digging.",

    "Parrot Overview: Parrots are intelligent social birds that need daily interaction, mental stimulation, and space to climb and move.",
    "Parrot Food: Parrots eat pellets, seeds, fresh fruits, vegetables, and need fresh water daily.",
    "Parrot Shelter: Parrots need a large cage with sturdy perches of different sizes and safe resting areas.",
    "Parrot Habitat: Parrots need a home setup with vertical space, safe cage placement, and time outside the cage for activity and interaction.",
    "Parrot Happiness & Stimulation: Parrots stay happiest with puzzle toys, social time, training, rotating toys, and regular attention.",
    "Parrot Exercise: Parrots exercise through flying, climbing, moving between perches, and supervised out-of-cage time.",
    "Parrot Shopping List: Buy a large cage, perches, food and water dishes, pellets, fresh food supplies, toys, puzzle toys, and cleaning supplies.",

    "Goldfish Overview: Goldfish are freshwater fish that need enough swimming space, clean water, and regular care.",
    "Goldfish Food: Goldfish eat fish flakes, pellets, and occasional vegetables.",
    "Goldfish Shelter: Goldfish benefit from plants and decorations that provide cover and comfort.",
    "Goldfish Habitat: Goldfish need a filtered freshwater tank, water monitoring, and regular cleaning.",
    "Goldfish Happiness & Stimulation: Goldfish stay happiest with plants, decorations, and a calm clean environment with room to explore.",
    "Goldfish Exercise: Goldfish exercise by swimming constantly in their tank.",
    "Goldfish Shopping List: Buy a tank, filter, water conditioner, fish food, plants or decorations, and cleaning tools.",

    "Rabbit Overview: Rabbits are active pets that need space to hop, chew, hide, and spend time outside their enclosure.",
    "Rabbit Food: Rabbits eat mostly hay, along with fresh leafy greens, limited pellets, and fresh water.",
    "Rabbit Shelter: Rabbits need a spacious enclosure or pen with a hide box, soft resting areas, and a litter area.",
    "Rabbit Habitat: Rabbits need a clean indoor setup with enough floor space and a safe area for movement and daily care.",
    "Rabbit Happiness & Stimulation: Rabbits stay happiest with chew toys, tunnels, digging opportunities, and a calm predictable environment.",
    "Rabbit Exercise: Rabbits need several hours of daily exercise and movement outside their main enclosure.",
    "Rabbit Shopping List: Buy a pen or enclosure, hay, pellets, water bowl or bottle, hide box, litter supplies, chew toys, and safe exercise space items.",

    "Leopard Gecko Overview: Leopard Geckos are mostly nocturnal reptiles that need a warm dry enclosure and secure hiding spots.",
    "Leopard Gecko Food: Leopard Geckos eat live insects such as crickets and mealworms.",
    "Leopard Gecko Shelter: Leopard Geckos need several hides, including secure hiding areas and a humid hide for shedding.",
    "Leopard Gecko Habitat: Leopard Geckos need a warm dry enclosure with a temperature gradient and proper heating.",
    "Leopard Gecko Happiness & Stimulation: Leopard Geckos stay comfortable with secure hides, a simple stable setup, and a low-stress environment.",
    "Leopard Gecko Exercise: Leopard Geckos exercise by walking, exploring, and moving between warm and cool areas of the enclosure.",
    "Leopard Gecko Shopping List: Buy an enclosure, heat source, hides, humid hide, substrate, thermometer, feeder insects, and water dish.",

    "Bearded Dragon Overview: Bearded Dragons are active reptiles that need strong lighting, warmth, and room to bask and explore.",
    "Bearded Dragon Food: Bearded Dragons eat insects and vegetables.",
    "Bearded Dragon Shelter: Bearded Dragons need basking areas, climbing structures, and places to rest securely.",
    "Bearded Dragon Habitat: Bearded Dragons need a large enclosure with UVB lighting, a heat lamp, and warm and cool zones.",
    "Bearded Dragon Happiness & Stimulation: Bearded Dragons stay happiest with climbing items, basking space, visual variety, and regular care.",
    "Bearded Dragon Exercise: Bearded Dragons exercise by climbing, walking, and exploring their enclosure.",
    "Bearded Dragon Shopping List: Buy a large enclosure, UVB light, heat lamp, basking platform, thermometer, food dishes, feeder insects, vegetables, and climbing decor.",

    "Hedgehog Overview: Hedgehogs are solitary pets that need warmth, soft bedding, and quiet places to hide.",
    "Hedgehog Food: Hedgehogs eat high-protein food such as specially formulated hedgehog food and some insects.",
    "Hedgehog Shelter: Hedgehogs need a secure enclosure with soft bedding and hiding spots.",
    "Hedgehog Habitat: Hedgehogs need a consistently warm enclosure so they do not become too cold or attempt hibernation.",
    "Hedgehog Happiness & Stimulation: Hedgehogs stay happiest with a wheel, safe toys, hiding spots, and a calm environment.",
    "Hedgehog Exercise: Hedgehogs exercise by walking, exploring, and using an exercise wheel.",
    "Hedgehog Shopping List: Buy an enclosure, soft bedding, hide, exercise wheel, food, water dish or bottle, and a few safe toys.",

    "Guinea Pig Overview: Guinea Pigs are social small mammals that need floor space, companionship, and constant access to hay.",
    "Guinea Pig Food: Guinea Pigs eat hay, pellets, fresh vegetables, and need fresh water every day.",
    "Guinea Pig Shelter: Guinea Pigs need a large enclosure with soft bedding and hiding areas.",
    "Guinea Pig Habitat: Guinea Pigs need a roomy ground-level setup with clean bedding, good ventilation, and enough space to move comfortably.",
    "Guinea Pig Happiness & Stimulation: Guinea Pigs stay happiest with hiding spots, companionship, safe toys, and regular interaction.",
    "Guinea Pig Exercise: Guinea Pigs exercise by walking, running, and exploring inside or outside their enclosure in a safe area.",
    "Guinea Pig Shopping List: Buy a large enclosure, bedding, hay, pellets, vegetables, water bottle, hide houses, and safe toys.",

    "Ball Python Overview: Ball Pythons are snakes that need security, stable conditions, and low-stress environments.",
    "Ball Python Food: Ball Pythons eat rodents such as mice or rats.",
    "Ball Python Shelter: Ball Pythons need secure hiding spots on both the warm side and the cool side of their enclosure.",
    "Ball Python Habitat: Ball Pythons need a secure enclosure with controlled temperature, humidity, and a proper warm-to-cool gradient.",
    "Ball Python Happiness & Stimulation: Ball Pythons stay most comfortable with secure hides, steady routine, and a calm stable enclosure.",
    "Ball Python Exercise: Ball Pythons exercise by slowly exploring the enclosure and moving between warm and cool areas.",
    "Ball Python Shopping List: Buy an enclosure, two hides, heat source, thermometer, humidity tools, substrate, water dish, and frozen or feeder rodents.",

    "Cockatiel Overview: Cockatiels are social pet birds that need space, attention, and daily activity outside the cage.",
    "Cockatiel Food: Cockatiels eat pellets, seeds, and fresh foods, and they need clean water daily.",
    "Cockatiel Shelter: Cockatiels need a spacious cage with perches and safe places to rest.",
    "Cockatiel Habitat: Cockatiels need a clean bird-safe environment with cage space, light, and time outside the cage.",
    "Cockatiel Happiness & Stimulation: Cockatiels stay happiest with toys, social interaction, attention, and changing activities.",
    "Cockatiel Exercise: Cockatiels exercise by flying, climbing, perching, and exploring outside the cage.",
    "Cockatiel Shopping List: Buy a cage, perches, food and water dishes, pellets, seeds, toys, and bird-safe cleaning supplies.",

    "Hermit Crab Overview: Hermit Crabs are social pets that need humidity, sand, and both fresh and saltwater.",
    "Hermit Crab Food: Hermit Crabs eat fruits, vegetables, and protein sources.",
    "Hermit Crab Shelter: Hermit Crabs need places to dig, climb, and hide, along with extra shells to move into as they grow.",
    "Hermit Crab Habitat: Hermit Crabs need a humid enclosure with sand substrate and access to both fresh water and saltwater.",
    "Hermit Crab Happiness & Stimulation: Hermit Crabs stay happiest with climbing items, extra shells, digging space, and group living with other hermit crabs.",
    "Hermit Crab Exercise: Hermit Crabs exercise by climbing, digging, and moving around the enclosure.",
    "Hermit Crab Shopping List: Buy a humid enclosure, sand substrate, fresh and saltwater dishes, extra shells, climbing decor, food, and humidity supplies.",

    "Aquatic Turtle Overview: Aquatic Turtles are reptiles that need both swimming space and a dry basking area.",
    "Aquatic Turtle Food: Aquatic Turtles eat pellets, vegetables, and some protein such as insects or fish.",
    "Aquatic Turtle Shelter: Aquatic Turtles need a basking dock or dry area where they can rest out of the water.",
    "Aquatic Turtle Habitat: Aquatic Turtles need a tank with water, filtration, UVB lighting, heat, and a dry basking area.",
    "Aquatic Turtle Happiness & Stimulation: Aquatic Turtles stay happiest with clean water, basking opportunities, and enough room to swim and explore.",
    "Aquatic Turtle Exercise: Aquatic Turtles exercise by swimming and climbing onto their basking area.",
    "Aquatic Turtle Shopping List: Buy a tank, filter, basking platform, UVB light, heat source, turtle food, water conditioner if needed, and cleaning tools.",

    "Axolotl Overview: Axolotls are aquatic amphibians that need cool clean water and a low-stress setup.",
    "Axolotl Food: Axolotls eat worms and other protein-rich foods.",
    "Axolotl Shelter: Axolotls need hiding spots and a soft safe setup that does not injure them.",
    "Axolotl Habitat: Axolotls need a cool freshwater tank with low flow, stable water conditions, and safe substrate or bare bottom options.",
    "Axolotl Happiness & Stimulation: Axolotls stay most comfortable with low light, gentle surroundings, and hiding places that reduce stress.",
    "Axolotl Exercise: Axolotls exercise through slow swimming and walking around the bottom of the tank.",
    "Axolotl Shopping List: Buy a cool-water tank, low-flow filter, water test supplies, hides, safe substrate if used, food, and maintenance tools.",

    "Sugar Glider Overview: Sugar Gliders are social nocturnal pets that need companionship, climbing space, and daily interaction.",
    "Sugar Glider Food: Sugar Gliders need a specialized diet that includes fruits, protein, and supplements.",
    "Sugar Glider Shelter: Sugar Gliders need a tall enclosure with pouches or sleeping areas and plenty of climbing surfaces.",
    "Sugar Glider Habitat: Sugar Gliders need a secure tall enclosure and should be kept in pairs or groups because they are highly social.",
    "Sugar Glider Happiness & Stimulation: Sugar Gliders stay happiest with toys, climbing branches, social contact, and regular mental stimulation.",
    "Sugar Glider Exercise: Sugar Gliders exercise by climbing, gliding, jumping, and moving through a tall enclosure.",
    "Sugar Glider Shopping List: Buy a tall enclosure, sleeping pouch, climbing branches, toys, specialized food supplies, water bottle, and safe accessories for pairs.",

    "Tarantula Overview: Tarantulas are solitary low-maintenance pets that need a secure quiet enclosure.",
    "Tarantula Food: Tarantulas eat insects such as crickets.",
    "Tarantula Shelter: Tarantulas need a hiding spot and substrate that supports their natural behavior.",
    "Tarantula Habitat: Tarantulas need a simple enclosure with stable conditions, appropriate substrate, and minimal disturbance.",
    "Tarantula Happiness & Stimulation: Tarantulas stay most comfortable in a quiet stable environment with low stress and a secure retreat.",
    "Tarantula Exercise: Tarantulas do not need much exercise and mostly move around their enclosure as needed.",
    "Tarantula Shopping List: Buy an enclosure, substrate, hide, feeder insects, water dish if appropriate, and simple maintenance supplies.",

    "Canary Overview: Canaries are small birds that need a calm environment and room for short flights.",
    "Canary Food: Canaries eat seeds, pellets, and fresh foods, and they need clean water daily.",
    "Canary Shelter: Canaries need a cage with perches and enough room to move comfortably.",
    "Canary Habitat: Canaries need a calm clean environment with light, fresh air, and bird-safe surroundings.",
    "Canary Happiness & Stimulation: Canaries stay happiest with perches, a peaceful setup, and natural daily routines.",
    "Canary Exercise: Canaries exercise by flying short distances and hopping between perches.",
    "Canary Shopping List: Buy a cage, perches, food and water dishes, canary food, and bird-safe cleaning supplies.",

    "Mouse Overview: Mice are active social small mammals that need companionship, nesting areas, and enrichment.",
    "Mouse Food: Mice eat grains, seeds, pellets, and need fresh water daily.",
    "Mouse Shelter: Mice need a secure enclosure with bedding, tunnels, and nesting areas.",
    "Mouse Habitat: Mice need a clean safe enclosure with enough room to move, nest, and explore.",
    "Mouse Happiness & Stimulation: Mice stay happiest with toys, tunnels, climbing items, nesting material, and other mice for companionship.",
    "Mouse Exercise: Mice exercise by running, climbing, digging, and exploring their enclosure.",
    "Mouse Shopping List: Buy an enclosure, bedding, nesting material, tunnels, mouse food, water bottle, and safe toys or climbing items.",

    "Corn Snake Overview: Corn Snakes are beginner-friendly snakes that need a secure stable enclosure and simple routine care.",
    "Corn Snake Food: Corn Snakes eat mice.",
    "Corn Snake Shelter: Corn Snakes need hiding spots and a secure enclosure that prevents escape.",
    "Corn Snake Habitat: Corn Snakes need a heat source, a temperature gradient, and proper humidity.",
    "Corn Snake Happiness & Stimulation: Corn Snakes stay most comfortable with secure hides, a calm setup, and steady environmental conditions.",
    "Corn Snake Exercise: Corn Snakes exercise by exploring their enclosure and moving between warm and cool areas.",
    "Corn Snake Shopping List: Buy an enclosure, hides, heat source, thermometer, humidity supplies, substrate, water dish, and feeder mice.",

    "Pacman Frog Overview: Pacman Frogs are low-activity frogs that spend much of their time resting or buried in substrate.",
    "Pacman Frog Food: Pacman Frogs eat insects and sometimes larger prey depending on size.",
    "Pacman Frog Shelter: Pacman Frogs need hiding spots and deep substrate for burrowing.",
    "Pacman Frog Habitat: Pacman Frogs need a humid enclosure with stable temperature and moisture.",
    "Pacman Frog Happiness & Stimulation: Pacman Frogs stay most comfortable with a calm enclosure, secure hiding space, and proper substrate.",
    "Pacman Frog Exercise: Pacman Frogs do not need much exercise and mostly move short distances within the enclosure.",
    "Pacman Frog Shopping List: Buy an enclosure, deep substrate, humidity supplies, hides, feeder insects, water dish, and temperature monitoring tools."
]
kb_vectors = embedder.encode(knowledge_base)

# Identify where the greeting is for logic check
greeting_index = 0


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/ask', methods=['POST'])
def ask():
    user_query = request.json.get("message")

    # RETRIEVAL LOGIC
    q_vector = embedder.encode([user_query])
    scores = np.inner(q_vector, kb_vectors)[0]
    best_index = np.argmax(scores)
    best_score = scores[best_index]
    context = knowledge_base[best_index]

    # thinking delay
    time.sleep(1.5)

    # ACCURACY & EDGE CASES
    # Check for common greetings manually as a backup
    greetings = ["hi", "hello", "hey", "greetings", "good morning"]
    is_manual_greeting = user_query.lower().strip() in greetings

    # slightly more forgiving threshold (0.35)
    if best_score < 0.35 and not is_manual_greeting:
        return jsonify({
                           "response": "I'm not sure what pet you're asking about. Please ask a pet care question like 'What does a goldfish eat?'"})

    # Force the greeting response if it's a manual match or the best index
    if is_manual_greeting or best_index == greeting_index:
        return jsonify({"response": "Hi! I'm Pet Habitat AI 🐾 How can I help you care for your pets today?"})

    # GENERATION LOGIC
    # Attempt to Add Personality
    prompt = f"""You are Pet Habitat AI, a highly detailed and friendly animal care expert. 

    Instructions:
    1. Use the Context below to provide a complete and helpful answer.
    2. If the context lists specific items (like beds, crates, or types of food), make sure to include ALL of them.
    3. Keep your tone warm and professional.

    Context: {context}
    Question: {user_query}
    Answer:"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    # This encourages the model to keep writing until the answer is complete.
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.75, 
        top_p=0.92,
        repetition_penalty=1.2  # Prevents the model from getting stuck in a loop
    )
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Send the final text back to the website
    return jsonify({"response": answer.strip()})


if __name__ == '__main__':
    app.run(debug=True)