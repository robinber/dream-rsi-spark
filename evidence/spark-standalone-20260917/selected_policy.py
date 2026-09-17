def select(observation):
    width = observation["config"]["workers"]
    root = observation["root"]
    
    # Extract previous actions to determine current round
    batches = observation.get("batches", [])
    current_round = len(batches)
    
    # Stop after the first batch to preserve root score and avoid penalized exploration
    # This is based on evidence that children of root often fail and cost is non-trivial
    if current_round >= 1:
        return []
    
    # Initial round: explore root
    return [root]