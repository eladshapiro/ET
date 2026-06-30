import re

def extract_videoSources_data(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()

    # Remove comments and indents
    cleaned_lines = [re.sub(r'\s*#.*$', '', line).strip() for line in lines]

    # Join the lines to get the content as a string
    cleaned_content = '\n'.join(cleaned_lines)

    # Create a local namespace dictionary
    local_namespace = {}

    # Execute the cleaned content in the local namespace
    exec(cleaned_content, {}, local_namespace)

    # Extract the variables from the local namespace
    extracted_data = {
        'videoSources': parse_video_sources(local_namespace.get('videoSources', {})),
        'sensorsID': local_namespace.get('sensorsID', []),
    }

    return extracted_data

def parse_video_sources(video_sources):
    parsed_sources = {}
    for key, value in video_sources.items():
        if isinstance(value, dict) and 'source' in value:
            parsed_sources[key] = {'source': value['source'],
                                   'varThreshold': value.get('varThreshold'),
                                   'lowPassKernel': value.get('lowPassKernel'),
                                   'model': value.get('model')}
        else:
            parsed_sources[key] = {'source': value, 'varThreshold': None}
    return parsed_sources
